"""Build measured commodities for a narrow ORE calibration report only."""
from __future__ import annotations

from datetime import date
from math import isclose, isfinite
from pathlib import Path
from re import fullmatch
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.ore_market_csv import read_ore_market_quotes
from ingot.conventions.calendars import resolve_calendar
from ingot.conventions.daycounts import day_counter
from ingot.market.commodity_calibration_evidence import (
    CommodityPriceDetails, CommodityPricePillar, CommodityVolatilityDetails, CommodityVolatilityNode,
)


def _field(parent: ET.Element, key: str, default: str = "") -> str:
    nodes = parent.findall(key)
    if len(nodes) > 1:
        raise ValueError(f"duplicate commodity configuration field {key}")
    return (nodes[0].text or "").strip() if nodes else default


def _allowed_children(node: ET.Element, allowed: set[str]) -> None:
    unexpected = sorted({element.tag for element in node} - allowed)
    if unexpected:
        raise ValueError(f"unrepresented commodity configuration field(s): {', '.join(unexpected)}")


def _config(root: ET.Element, section: str, tag: str, curve_id: str, currency: str) -> ET.Element:
    selected = [node for node in root.findall(f"./{section}/{tag}")
                if _field(node, "CurveId") == curve_id]
    if len(selected) != 1 or _field(selected[0], "Currency") != currency:
        raise ValueError("missing, duplicate or inconsistent commodity curve configuration")
    return selected[0]


def _calendar(label: str) -> ql.Calendar:
    calendar = resolve_calendar(label)
    if calendar is None:
        raise ValueError(f"unsupported source commodity calendar {label!r}")
    return calendar


def _flag(text: str) -> bool:
    value = text.casefold()
    if value in {"true", "yes", "y", "1"}:
        return True
    if value in {"false", "no", "n", "0"}:
        return False
    raise ValueError(f"invalid source commodity boolean {text!r}")


def build_commodity_price_calibration(
    config: ET.Element, market_file: Path, asof: date, reference: str,
) -> CommodityPriceDetails:
    """Price the actual dated outright nodes of a default T+2 Linear curve."""
    _, ccy, curve_id = reference.split("/")
    node = _config(config, "CommodityCurves", "CommodityCurve", curve_id, ccy)
    _allowed_children(node, {"CurveId", "CurveDescription", "Currency", "Type", "SpotQuote", "Quotes",
                             "DayCounter", "InterpolationMethod", "Extrapolation", "Conventions"})
    if (_field(node, "Type", "Direct") != "Direct"
            or _field(node, "InterpolationMethod", "Linear") != "Linear"
            or _field(node, "Conventions")):
        raise ValueError("commodity calibration supports only Direct Linear default outright conventions")
    if not _flag(_field(node, "Extrapolation", "false")):
        # Pinned CommodityCurve queries as-of plus one day on build; this
        # case only supports the native successfully built T+2 spot curve.
        raise ValueError("default T+2 price calibration needs enabled source extrapolation")
    spot_id = _field(node, "SpotQuote")
    spot_fields = spot_id.split("/")
    if (len(spot_fields) != 4 or tuple(spot_fields[:2]) != ("COMMODITY", "PRICE")
            or not spot_fields[2] or spot_fields[3] != ccy):
        raise ValueError("selected price curve requires an explicit matching commodity spot quote")
    tables = node.findall("Quotes")
    if len(tables) != 1:
        raise ValueError("selected commodity curve needs exactly one forward quote list")
    _allowed_children(tables[0], {"Quote"})
    spot_date = _calendar(ccy).advance(ql.Date.from_date(asof), 2, ql.Days).to_date()
    dated = [(spot_date, spot_id)]
    for quote in tables[0]:
        if quote.attrib:
            raise ValueError("commodity quote attributes are outside the dated outright scope")
        quote_id = (quote.text or "").strip()
        fields = quote_id.split("/")
        if (len(fields) != 5 or tuple(fields[:2]) != ("COMMODITY_FWD", "PRICE")
                or fields[2:4] != spot_fields[2:4]
                or not fullmatch(r"\d{4}-\d{2}-\d{2}|\d{8}", fields[4])):
            raise ValueError("commodity calibration requires matching dated outright forward quotes")
        dated.append((date.fromisoformat(fields[4]), quote_id))
    dated.sort()
    if (len(dated) < 2 or any(day <= asof for day, _ in dated)
            or len({day for day, _ in dated}) != len(dated)):
        raise ValueError("commodity price nodes must have distinct future dates")
    clock = day_counter(_field(node, "DayCounter") or "A365")
    reference_day = ql.Date.from_date(asof)
    times = [clock.yearFraction(reference_day, ql.Date.from_date(day)) for day, _ in dated]
    quotes, _ = read_ore_market_quotes(market_file, asof, {key for _, key in dated})
    values = [quotes[key] for _, key in dated]
    if not all(isfinite(value) for value in values):
        raise ValueError("non-finite selected commodity price")
    curve = ql.LinearInterpolation(times, values)
    pillars = tuple(CommodityPricePillar(day, time, key, curve(time, True))
                    for ((day, key), time) in zip(dated, times, strict=True))
    if not all(isclose(p.price, quotes[p.quote_id], abs_tol=1e-11, rel_tol=2e-15) for p in pillars):
        raise ArithmeticError("built commodity price term structure did not reprice its source nodes")
    return CommodityPriceDetails(curve_id, ccy, ql.NullCalendar().name(), clock.name(), pillars)


def _no_vol_report_grid(config: ET.Element, node: ET.Element) -> None:
    controls = (*config.findall("./ReportConfiguration/CommodityVolatilities/Report"),
                *node.findall("Report"))
    for report in controls:
        names = {"ReportOnDeltaGrid", "ReportOnMoneynessGrid"}
        if any(_flag(_field(report, flag, "false")) for flag in names):
            raise ValueError("commodity volatility report grids are outside the scoped metadata report")
        _allowed_children(report, names)


def _axes(surface: ET.Element, label: str) -> tuple[str, ...]:
    names = tuple(name.strip() for name in _field(surface, label).split(","))
    if not all(names) or len(set(names)) != len(names):
        raise ValueError(f"invalid distinct commodity volatility {label}")
    return names


def build_commodity_volatility_calibration(
    config: ET.Element, market_file: Path, asof: date, reference: str,
) -> CommodityVolatilityDetails:
    """Build and re-query every source absolute-strike Black-variance node."""
    _, ccy, curve_id = reference.split("/")
    node = _config(config, "CommodityVolatilities", "CommodityVolatility", curve_id, ccy)
    _no_vol_report_grid(config, node)
    _allowed_children(node, {"CurveId", "CurveDescription", "Currency", "Calendar", "DayCounter",
                             "StrikeSurface", "Report"})
    surfaces = node.findall("StrikeSurface")
    if len(surfaces) != 1:
        raise ValueError("commodity metadata requires one explicit absolute StrikeSurface")
    surface = surfaces[0]
    _allowed_children(surface, {"Expiries", "Strikes", "TimeInterpolation", "StrikeInterpolation",
                                "Extrapolation", "TimeExtrapolation", "StrikeExtrapolation",
                                "VolatilityType", "QuoteType"})
    if (_field(surface, "VolatilityType", "Lognormal") != "Lognormal"
            or _field(surface, "QuoteType", "Volatility") != "Volatility"
            or _field(surface, "TimeInterpolation", "Linear") != "Linear"
            or _field(surface, "StrikeInterpolation", "Linear") != "Linear"
            or _field(surface, "TimeExtrapolation", "Flat") != "Flat"
            or _field(surface, "StrikeExtrapolation", "Flat") != "Flat"):
        raise ValueError("unrepresented commodity absolute lognormal surface convention")
    calendar = _calendar(_field(node, "Calendar"))
    clock = day_counter(_field(node, "DayCounter") or "A365")
    reference_day = ql.Date.from_date(asof)
    strikes = sorted((float(name), name) for name in _axes(surface, "Strikes"))
    names = _axes(surface, "Expiries")
    if any(not fullmatch(r"[1-9]\d*[DWMY]", tenor) for tenor in names):
        raise ValueError("commodity metadata requires explicit single-period expiries")
    expiries = sorted((calendar.adjust(reference_day + ql.Period(tenor), ql.Following), tenor)
                      for tenor in names)
    if (len(strikes) < 2 or any(not isfinite(k) or k <= 0 for k, _ in strikes)
            or len({k for k, _ in strikes}) != len(strikes)
            or any(day <= reference_day for day, _ in expiries)
            or len({day.serialNumber() for day, _ in expiries}) != len(expiries)):
        raise ValueError("commodity volatility requires distinct positive strikes and future expiries")
    quote_ids = tuple(tuple(f"COMMODITY_OPTION/RATE_LNVOL/{curve_id}/{ccy}/{tenor}/{strike}"
                            for _, tenor in expiries) for _, strike in strikes)
    quotes, _ = read_ore_market_quotes(market_file, asof, {key for row in quote_ids for key in row})
    if not all(isfinite(value) and value > 0 for value in quotes.values()):
        raise ValueError("commodity Black volatility quotes must be finite and positive")
    vols = ql.Matrix(len(strikes), len(expiries))
    for i, row in enumerate(quote_ids):
        for j, key in enumerate(row):
            vols[i][j] = quotes[key]
    black = ql.BlackVarianceSurface(reference_day, calendar, [day for day, _ in expiries],
                                    [strike for strike, _ in strikes], vols, clock)
    if _flag(_field(surface, "Extrapolation", "false")):
        black.enableExtrapolation()
    nodes = tuple(
        CommodityVolatilityNode(day.to_date(), strike, quote_ids[i][j],
                                black.blackVol(day, strike))
        for i, (strike, _) in enumerate(strikes)
        for j, (day, _) in enumerate(expiries)
    )
    if not all(isclose(p.volatility, quotes[p.quote_id], abs_tol=1e-15, rel_tol=2e-15) for p in nodes):
        raise ArithmeticError("built commodity Black variance surface did not reprice its source nodes")
    return CommodityVolatilityDetails(curve_id, black.calendar().name(), black.dayCounter().name(), nodes)
