"""Raw source equity dividend and bounded legacy one-node ATM curve construction."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite, log
from pathlib import Path
import re
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.ore_market_csv import read_ore_market_quotes
from ingot.adapters.ore_equity_source_xml import optional_text, source_boolean, unique_node
from ingot.conventions.daycounts import day_counter
from ingot.market.equity_option import EquityBlackVolatilityPoint, EquitySpotQuote, equity_forward_level
from ingot.market.ql_conventions import _source_calendar

_EQUITY_FIELDS = frozenset({"CurveId", "CurveDescription", "Currency", "ForecastingCurve", "Type",
                            "SpotQuote", "Quotes", "DayCounter", "Calendar", "DividendInterpolation",
                            "DividendExtrapolation", "Extrapolation"})
_VOLATILITY_FIELDS = frozenset({"CurveId", "CurveDescription", "Currency", "Dimension",
                                "Expiries", "DayCounter", "Calendar", "Report", "Strikes",
                                "TimeExtrapolation", "StrikeExtrapolation"})
_DATE = re.compile(r"\d{4}-?\d{2}-?\d{2}\Z")
_TENOR = re.compile(r"[1-9][0-9]*[DWMY]\Z")


@dataclass(frozen=True, slots=True)
class SourceEquityDividend:
    reference: str
    forecast_reference: str
    quote_ids: tuple[str, ...]
    spot: EquitySpotQuote
    forecast: ql.YieldTermStructure
    curve: ql.YieldTermStructure


@dataclass(frozen=True, slots=True)
class SourceEquityAtm:
    reference: str
    point: EquityBlackVolatilityPoint
    display_day_counter: str
    display_calendar: str


def equity_definition(config: ET.Element, *, reference: str, volatility: bool = False) -> ET.Element:
    prefix, ccy, identity = reference.split("/")
    expected = "EquityVolatility" if volatility else "Equity"
    section, tag = ("EquityVolatilities", "EquityVolatility") if volatility else ("EquityCurves", "EquityCurve")
    nodes = [node for node in config.findall(f"./{section}/{tag}")
             if (node.findtext("CurveId") or "").strip() == identity]
    if (prefix != expected or len(nodes) != 1 or nodes[0].attrib
            or optional_text(nodes[0], "Currency") != ccy):
        raise ValueError(f"{reference}: missing, ambiguous or different-currency configuration")
    node = nodes[0]
    fields = tuple(child.tag for child in node)
    supported = _VOLATILITY_FIELDS if volatility else _EQUITY_FIELDS
    if len(set(fields)) != len(fields) or set(fields) - supported:
        raise ValueError(f"{reference}: unrepresented equity calibration source fields")
    return node


def source_equity_forecast_reference(node: ET.Element, currency: str) -> str:
    key = optional_text(node, "ForecastingCurve")
    if not key or "/" in key:
        raise ValueError("equity forecast requires an explicit physical yield curve ID")
    return f"Yield/{currency}/{key}"


def _price_date(token: str, today: ql.Date, calendar: ql.Calendar) -> ql.Date:
    if _DATE.fullmatch(token):
        compact = token.replace("-", "")
        day = date(int(compact[:4]), int(compact[4:6]), int(compact[6:]))
        return ql.Date.from_date(day)
    if _TENOR.fullmatch(token):
        return calendar.adjust(today + ql.Period(token), ql.Following)
    raise ValueError(f"unknown explicit equity quote maturity {token!r}")


def _read_quotes(path: Path, asof: date, ids: tuple[str, ...]) -> dict[str, float]:
    selected, duplicates = read_ore_market_quotes(path, asof, set(ids))
    if duplicates or any(not isfinite(x) for x in selected.values()):
        raise ValueError("selected equity quotes must be unique and finite")
    return selected


def build_source_equity_dividend(
    node: ET.Element, *, reference: str, asof: date, forecast_reference: str,
    forecast: ql.YieldTermStructure, market_file: Path,
) -> SourceEquityDividend:
    """Use source dividend rates or cash-and-carry forwards, never payment DFs."""
    _, currency, identity = reference.split("/")
    if forecast_reference != source_equity_forecast_reference(node, currency):
        raise ValueError("equity forecast role is not its configured physical reference")
    mode = optional_text(node, "Type")
    prefixes = {"DividendYield": "EQUITY_DIVIDEND/RATE/", "ForwardPrice": "EQUITY_FWD/PRICE/"}
    if mode not in prefixes:
        raise ValueError("equity dividends require explicit DividendYield or ForwardPrice source")
    interp = unique_node(node, "DividendInterpolation")
    if interp is not None and (interp.attrib or len(interp) != 2
            or optional_text(interp, "InterpolationVariable") != "Zero"
            or optional_text(interp, "InterpolationMethod") != "Linear"):
        raise ValueError("equity dividends require linear continuous-zero interpolation")
    raw_extrapolate = source_boolean(optional_text(node, "Extrapolation", default="false"), "equity Extrapolation")
    tail_extrapolate = source_boolean(optional_text(node, "DividendExtrapolation", default="false"),
                                      "equity DividendExtrapolation")
    # Beyond-the-forecast FlatForwardDividendCurve is not furnished by Python
    # QuantLib. The reporting adapter deliberately requires its entire grid
    # to be inside the exact built horizon before sampling it.
    if raw_extrapolate and tail_extrapolate:
        raise ValueError("ambiguous simultaneous equity dividend extrapolation policies")

    date0 = ql.Date.from_date(asof)
    if forecast.referenceDate() != date0:
        raise ValueError("equity forecast reference date differs from as-of")
    dc = day_counter(optional_text(node, "DayCounter", default="A365") or "A365")
    configured_calendar = optional_text(node, "Calendar")
    if _source_calendar(configured_calendar or currency) is None:
        raise ValueError("unresolved equity source calendar")
    spot_id = optional_text(node, "SpotQuote")
    if spot_id != f"EQUITY/PRICE/{identity}/{currency}":
        raise ValueError("equity spot quote ID differs from selected physical underlying")
    quotes = unique_node(node, "Quotes")
    ids = () if quotes is None else tuple((n.text or "").strip() for n in quotes)
    quote_prefix = prefixes[mode] + f"{identity}/{currency}/"
    if (not ids or len(set(ids)) != len(ids) or quotes.attrib
            or any(n.tag != "Quote" or n.attrib or len(n) for n in quotes)
            or not all(q.startswith(quote_prefix) for q in ids)):
        raise ValueError("equity dividend quotes must explicitly bind the selected physical underlying")
    raw = _read_quotes(market_file, asof, (spot_id, *ids))
    spot = EquitySpotQuote(spot_id, identity, currency, asof, raw[spot_id])
    quote_calendar = ql.WeekendsOnly()  # native MarketDatum resolves these before EquityCurve is built
    dated = []
    for key in ids:
        maturity = _price_date(key.removeprefix(quote_prefix), date0, quote_calendar)
        if maturity <= date0:
            raise ValueError("expired equity dividend quote is outside this source subset")
        value = raw[key]
        if mode == "ForwardPrice":
            if value <= 0:
                raise ValueError("equity forward quote must be strictly positive")
            t = dc.yearFraction(date0, maturity)
            # Native EquityCurve calls the forecast curve on the dividend
            # time coordinate, not on the equivalent calendar date.
            value = log(spot.value / value) / t + forecast.zeroRate(t, ql.Continuous).rate()
        dated.append((maturity, value))
    dated.sort(key=lambda x: x[0])
    dates, rates = (list(values) for values in zip(*dated, strict=True))
    if len(set(dates)) != len(dates):
        raise ValueError("equity dividend quote maturities are not unique")
    if len(dates) == 1:
        curve = ql.FlatForward(date0, rates[0], dc)
    else:
        dates.insert(0, date0)
        rates.insert(0, rates[0])
        if forecast.maxDate() > dates[-1]:
            dates.append(forecast.maxDate())
            rates.append(rates[-1])
        curve = ql.ZeroCurve(dates, rates, dc)
    return SourceEquityDividend(reference, forecast_reference, (spot_id, *ids), spot, forecast, curve)


def _unsupported_volatility_grid(config: ET.Element, surface: ET.Element) -> None:
    overall = unique_node(config, "./ReportConfiguration/EquityVolatilities/Report")
    local = unique_node(surface, "./Report")

    def enabled(field: str, default: str) -> str:
        # Native effectiveReportConfig is field-by-field local over global.
        default_value = default if overall is None else optional_text(overall, field, default=default)
        return default_value if local is None else optional_text(local, field, default=default_value)

    flags = ("ReportOnDeltaGrid", "ReportOnMoneynessGrid", "ReportOnStrikeGrid", "ReportOnStrikeSpreadGrid")
    if (any(source_boolean(enabled(flag, "false"), flag) for flag in flags)
            or enabled("Expiries", "") or enabled("ContinuationExpiry", "")):
        raise ValueError("effective equity volatility report grid is unsupported; metadata is not a grid substitute")


def build_source_equity_atm(
    config: ET.Element, *, reference: str, dividend: SourceEquityDividend,
    asof: date, market_file: Path,
) -> SourceEquityAtm:
    node = equity_definition(config, reference=reference, volatility=True)
    _unsupported_volatility_grid(config, node)
    _, currency, identity = reference.split("/")
    if (identity != dividend.spot.underlying_id or currency != dividend.spot.currency
            or optional_text(node, "Dimension") != "ATM" or optional_text(node, "Strikes")
            or any(optional_text(node, tag, default="Flat") != "Flat"
                   for tag in ("TimeExtrapolation", "StrikeExtrapolation"))):
        raise ValueError("equity volatility requires the exact underlying and legacy flat single-node ATM source")
    expiry = optional_text(node, "Expiries")
    clock = optional_text(node, "DayCounter", default="A365")
    calendar_label = optional_text(node, "Calendar")
    cal = _source_calendar(calendar_label or currency)
    if cal is None:
        raise ValueError("unresolved equity volatility source calendar")
    today = ql.Date.from_date(asof)
    maturity = _price_date(expiry, today, cal)
    if maturity <= today:
        raise ValueError("selected equity ATM quote must remain live")
    dc = day_counter(clock)
    quote_id = f"EQUITY_OPTION/RATE_LNVOL/{identity}/{currency}/{expiry}/ATMF"
    raw = _read_quotes(market_file, asof, (quote_id,))[quote_id]
    strike = equity_forward_level(dividend.spot.value, dividend.curve.discount(maturity),
                                  dividend.forecast.discount(maturity))
    point = EquityBlackVolatilityPoint(quote_id, identity, currency, asof,
                                      maturity.to_date(), strike, raw, clock)
    if point.volatility <= 0:
        raise ValueError("selected equity ATM quote must be positive")
    surface = ql.BlackVarianceCurve(today, [maturity], [point.volatility], dc)
    if abs(surface.blackVol(maturity, strike) - point.volatility) > 1e-14:
        raise ValueError("selected equity ATM volatility did not reprice its source node")
    return SourceEquityAtm(reference, point, clock, calendar_label or "na")
