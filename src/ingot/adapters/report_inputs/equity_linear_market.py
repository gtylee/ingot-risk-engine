"""Bind equity source roles and aligned ORE zero/ATM sensitivity nodes."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.direct_zero import build_selected_direct_zero_curve
from ingot.adapters.market_inputs.ore_market_csv import read_ore_market_quotes
from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.adapters.ore_xml import _single_text
from ingot.adapters.report_inputs.equity_linear_source import EquityLinearSource, _fields, _text_fields
from ingot.adapters.risk_inputs.ore_equity_risk_nodes import _selected_config, _shift
from ingot.errors import UnsupportedInputError
from ingot.market.equity_option import EquitySpotQuote
from ingot.market.native_inputs import DatedCurve
from ingot.risk_factors import BuiltNodeKey, OREFactorLabel, QuoteKey, RiskFactorKey
from ingot.sensitivity.types import ResolvedShift

_CLOCK = ql.Actual365Fixed()


@dataclass(frozen=True, slots=True)
class EquityLinearMarket:
    source: EquityLinearSource
    spot_quote: str
    vol_quote: str
    pay_curve: DatedCurve
    forecast_curve: DatedCurve
    dividend_curve: DatedCurve
    spot: float
    vol: float

    def spot_at(self, value: float) -> EquitySpotQuote:
        info = self.source
        return EquitySpotQuote(self.spot_quote, info.name, info.currency, info.asof, value)


@dataclass(frozen=True, slots=True)
class EquityCurveAxis:
    curve: DatedCurve
    keys: tuple[RiskFactorKey, ...]
    dates: tuple[date, ...]

    def with_nodes(self, nodes: Mapping[RiskFactorKey, float],
                   base: Mapping[RiskFactorKey, float]) -> DatedCurve:
        if all(nodes[key] == base[key] for key in self.keys):
            return self.curve
        asof = self.curve.knots[0][0]
        today = ql.Date.from_date(asof)
        knots = ((asof, 1.0), *(
            (day, ql.InterestRate(nodes[key], _CLOCK, ql.Continuous, ql.Annual).discountFactor(
                today, ql.Date.from_date(day)))
            for key, day in zip(self.keys, self.dates, strict=True)
        ))
        return DatedCurve(self.curve.curve_id, self.curve.currency, knots,
                          provenance=self.curve.provenance)


@dataclass(frozen=True, slots=True)
class EquityLinearRisk:
    market: EquityLinearMarket
    shifts: tuple[ResolvedShift, ...]
    values: Mapping[RiskFactorKey, float]
    spot_key: RiskFactorKey
    pay_axis: EquityCurveAxis
    forecast_axis: EquityCurveAxis
    dividend_axis: EquityCurveAxis
    vol_by_expiry: Mapping[date, RiskFactorKey]


def _mapping(roles, section: str, key: str, *, required_roles: tuple[str, ...]) -> str:
    references = []
    for name in required_roles:
        role = roles.get(name)
        if not role or role.requested_configuration != role.selected_configuration:
            raise UnsupportedInputError(f"equity requires explicit {name} market configuration")
        mapping = role.objects[section]
        if mapping.source_ids.get(key) != mapping.selected_id or not mapping.values.get(key):
            raise UnsupportedInputError(f"equity requires an explicit {name} {section}/{key} binding")
        references.append(mapping.values[key])
    if len(set(references)) != 1:
        raise UnsupportedInputError(f"equity market role mismatch for {section}/{key}")
    return references[0]


def _curve_id(reference: str, prefix: str, currency: str) -> str:
    components = reference.split("/")
    if len(components) != 3 or components[:2] != [prefix, currency] or not components[2]:
        raise UnsupportedInputError(f"equity source reference {reference!r} differs from configured role")
    return components[2]


def _tenors(raw: str | None, asof: date, description: str) -> tuple[tuple[str, date], ...]:
    labels = tuple(text.strip() for text in (raw or "").split(","))
    if not all(labels) or len(labels) != len(set(labels)):
        raise UnsupportedInputError(f"{description} requires explicit unique tenors")
    today = ql.Date.from_date(asof)
    try:
        pairs = tuple((label, (today + ql.Period(label)).to_date()) for label in labels)
    except RuntimeError as exc:
        raise UnsupportedInputError(f"unsupported {description} tenor") from exc
    dates = (asof, *(day for _, day in pairs))
    if any(a >= b for a, b in zip(dates, dates[1:])):
        raise UnsupportedInputError(f"{description} dates must strictly increase after asof")
    return pairs


def read_equity_linear_market(source: EquityLinearSource) -> EquityLinearMarket:
    files = source.files
    name, currency, asof = source.name, source.currency, source.asof
    roles = resolve_market_roles(source.root, files["marketConfigFile"].path)
    role_names = ("pricing", "sensitivity") if "sensitivity" in files else ("pricing",)
    if "simulation" in roles and "sensitivity" in files:
        role_names += ("simulation",)
    role = roles["pricing"]
    config = ET.fromstring(files["curveConfigFile"].contents)
    if config.tag != "CurveConfiguration":
        raise UnsupportedInputError("equity market requires ORE CurveConfiguration")
    equity_id = _curve_id(_mapping(roles, "EquityCurves", name, required_roles=role_names),
                          "Equity", currency)
    vol_id = _curve_id(_mapping(roles, "EquityVolatilities", name, required_roles=role_names),
                       "EquityVolatility", currency)
    eq = _selected_config(config, "EquityCurves", "EquityCurve", equity_id)
    vol = _selected_config(config, "EquityVolatilities", "EquityVolatility", vol_id)
    _fields(eq, {"CurveId", "Currency", "Calendar", "ForecastingCurve", "Type",
                 "SpotQuote", "Quotes", "DayCounter", "Extrapolation"},
            {"CurveDescription", "DividendInterpolation"})
    _fields(vol, {"CurveId", "Currency", "Calendar", "Dimension", "Expiries", "DayCounter"},
            {"CurveDescription"})
    _text_fields(eq, {"CurveId", "Currency", "Calendar", "ForecastingCurve", "Type",
                      "SpotQuote", "DayCounter", "Extrapolation"})
    _text_fields(vol, {"CurveId", "Currency", "Calendar", "Dimension", "Expiries", "DayCounter"})
    if (eq.findtext("Currency") != currency or vol.findtext("Currency") != currency
            or eq.findtext("Type") != "DividendYield" or vol.findtext("Dimension") != "ATM"
            or any(node.findtext("Calendar") != "NullCalendar" or node.findtext("DayCounter") != "A365"
                   for node in (eq, vol))
            or eq.findtext("Extrapolation") != "true"):
        raise UnsupportedInputError("equity market requires flat A365 dividend yield and ATM lognormal vol")
    quotes = eq.find("Quotes")
    _fields(quotes, {"Quote"})
    _text_fields(quotes, {"Quote"})
    interpolation = eq.find("DividendInterpolation")
    if interpolation is not None:
        _fields(interpolation, {"InterpolationVariable", "InterpolationMethod"})
        if (interpolation.findtext("InterpolationVariable"),
                interpolation.findtext("InterpolationMethod")) != ("Zero", "Linear"):
            raise UnsupportedInputError("unsupported dividend interpolation")
    expiry = _tenors(vol.findtext("Expiries"), asof, "equity source volatility")
    if len(expiry) != 1:
        raise UnsupportedInputError("equity source must contain one flat ATM volatility quote")
    spot_id = _single_text(eq, "SpotQuote", "equity spot quote")
    div_id = _single_text(quotes, "Quote", "equity dividend quote")
    div_prefix = f"EQUITY_DIVIDEND/RATE/{equity_id}/{currency}/"
    if spot_id != f"EQUITY/PRICE/{equity_id}/{currency}" or not div_id.startswith(div_prefix):
        raise UnsupportedInputError("equity quote identity does not match selected source")
    if len(_tenors(div_id.removeprefix(div_prefix), asof, "equity source dividend")) != 1:
        raise UnsupportedInputError("equity dividend source requires one quoted tenor")
    vol_key = f"EQUITY_OPTION/RATE_LNVOL/{vol_id}/{currency}/{expiry[0][0]}/ATMF"
    raw, duplicates = read_ore_market_quotes(files["marketDataFile"].path, asof, {spot_id, div_id, vol_key})
    if duplicates or not all(isfinite(value) for value in raw.values()) or min(raw[spot_id], raw[vol_key]) <= 0:
        raise UnsupportedInputError("equity quotes must be unique, finite and positive for spot/vol")

    forecast = _single_text(eq, "ForecastingCurve", "equity forecast role")
    carry = _mapping(roles, "YieldCurves", forecast, required_roles=role_names)
    payment = _mapping(roles, "DiscountingCurves", currency, required_roles=role_names)
    if any(any(key.casefold() == forecast.casefold()
               for key in roles[role_name].objects["IndexForwardingCurves"].values)
           for role_name in role_names):
        raise UnsupportedInputError("equity benchmark has an ambiguous index forwarding alias")
    # The native equity curve specification names a physical forecast curve;
    # the scenario benchmark's named role must resolve to that same curve.
    if (_curve_id(carry, "Yield", currency) != forecast
            or _curve_id(payment, "Yield", currency) == forecast):
        raise UnsupportedInputError("equity requires separate confirmed forecast and payment roles")

    def build(section: str, key: str) -> DatedCurve:
        raw_curve = build_selected_direct_zero_curve(
            asof=asof, market_role=role, object_section=section, market_key=key,
            curve_config_file=files["curveConfigFile"].path, conventions_file=files["conventionsFile"].path,
            market_file=files["marketDataFile"].path,
        )
        expected = {"curveconfig.xml": files["curveConfigFile"].sha256,
                    "conventions.xml": files["conventionsFile"].sha256,
                    files["marketDataFile"].path.name: files["marketDataFile"].sha256}
        if dict(raw_curve.source_sha256) != expected:
            raise UnsupportedInputError("selected equity curve input receipt changed")
        result = raw_curve.result
        if result.curve.dayCounter().name() != _CLOCK.name():
            raise UnsupportedInputError("equity direct-zero curves must use A365 Fixed")
        return DatedCurve(raw_curve.curve_id, currency,
                          ((asof, 1.0), *zip(result.pillar_dates, result.discount_factors, strict=True)),
                          provenance=source.provenance)

    pay = build("DiscountingCurves", currency)
    carry_curve = build("YieldCurves", forecast)
    horizon = max(trade.maturity for trade in source.trades)
    # A one-quote DividendYield source is a flat continuous curve in ORE.
    flat = ql.FlatForward(ql.Date.from_date(asof), raw[div_id], _CLOCK, ql.Continuous, ql.Annual)
    dates = {trade.maturity for trade in source.trades}
    if "simulation" in files:
        sim = ET.fromstring(files["simulation"].contents)
        dates |= {d for _, d in _tenors(sim.findtext("./Market/Equities/DividendTenors"), asof, "dividend simulation")}
    dividend = DatedCurve(f"equity-dividend/{equity_id}", currency,
                          ((asof, 1.0), *((d, flat.discount(ql.Date.from_date(d))) for d in sorted(dates))),
                          provenance=source.provenance)
    if horizon > min(pay.knots[-1][0], carry_curve.knots[-1][0]):
        raise UnsupportedInputError("equity maturity exceeds selected yield-curve horizon")
    return EquityLinearMarket(source, spot_id, vol_key, pay, carry_curve, dividend, raw[spot_id], raw[vol_key])


def _only_child(node: ET.Element, tag: str, attr: str, value: str) -> ET.Element:
    _fields(node, {tag})
    result = node[0]
    if result.attrib != {attr: value}:
        raise UnsupportedInputError(f"equity sensitivity requires an explicit {tag} identity")
    names = [child.tag for child in result]
    if len(names) != len(set(names)) or any(child.attrib or len(child) for child in result):
        raise UnsupportedInputError(f"unsupported {tag} sensitivity fields")
    return result


def read_equity_linear_risk(market: EquityLinearMarket) -> EquityLinearRisk:
    source = market.source
    currency, name, asof = source.currency, source.name, source.asof
    r = ET.fromstring(source.files["simulation"].contents)
    if r.tag != "Simulation":
        raise UnsupportedInputError("equity sensitivity requires Simulation XML")
    _fields(r, {"Market"})
    sim = r[0]
    _fields(sim, {"BaseCurrency", "Currencies", "BenchmarkCurves", "YieldCurves",
                  "Equities", "EquityVolatilities"})
    _text_fields(sim, {"BaseCurrency"})
    _fields(sim.find("Currencies"), {"Currency"})
    _text_fields(sim.find("Currencies"), {"Currency"})
    bench = sim.find("BenchmarkCurves")
    _fields(bench, {"BenchmarkCurve"})
    _fields(bench[0], {"Name", "Currency"})
    _text_fields(bench[0], {"Name", "Currency"})
    if (sim.findtext("BaseCurrency") != currency or sim.findtext("Currencies/Currency") != currency
            or bench[0].findtext("Name") != market.forecast_curve.curve_id
            or bench[0].findtext("Currency") != currency):
        raise UnsupportedInputError("simulation benchmark and report/forecast currencies differ")
    yield_parent = sim.find("YieldCurves")
    _fields(yield_parent, {"Configuration"})
    yield_cfg = yield_parent[0]
    _fields(yield_cfg, {"Tenors", "Interpolation", "Extrapolation"})
    _text_fields(yield_cfg, {"Tenors", "Interpolation", "Extrapolation"})
    if (yield_cfg.findtext("Interpolation"), yield_cfg.findtext("Extrapolation")) != ("LogLinear", "FlatFwd"):
        raise UnsupportedInputError("equity sensitivity requires log-linear discount interpolation")
    s_eq, s_vol = sim.find("Equities"), sim.find("EquityVolatilities")
    _fields(s_eq, {"Names", "SimulateDividendYield", "DividendTenors"})
    _fields(s_vol, {"Names", "Simulate", "ReactionToTimeDecay", "Expiries", "SimulateATMOnly"})
    for node in (s_eq, s_vol):
        _fields(node.find("Names"), {"Name"})
        _text_fields(node.find("Names"), {"Name"})
        _text_fields(node, {child.tag for child in node if child.tag != "Names"})
        if node.findtext("./Names/Name") != name:
            raise UnsupportedInputError("equity simulation name differs from portfolio")
    if (s_eq.findtext("SimulateDividendYield") != "true" or s_vol.findtext("Simulate") != "true"
            or s_vol.findtext("SimulateATMOnly") != "true"
            or s_vol.findtext("ReactionToTimeDecay") != "ForwardVariance"):
        raise UnsupportedInputError("equity simulation requires explicit dividend and ATM-vol nodes")
    yield_grid = _tenors(yield_cfg.findtext("Tenors"), asof, "equity yield simulation")
    div_grid = _tenors(s_eq.findtext("DividendTenors"), asof, "equity dividend simulation")
    vol_grid = _tenors(s_vol.findtext("Expiries"), asof, "equity volatility simulation")

    sens = ET.fromstring(source.files["sensitivity"].contents)
    if sens.tag != "SensitivityAnalysis":
        raise UnsupportedInputError("equity sensitivity requires SensitivityAnalysis XML")
    _fields(sens, {"DiscountCurves", "YieldCurves", "EquitySpots",
                   "DividendYieldCurves", "EquityVolatilities"})
    specs: list[ResolvedShift] = []
    base: dict[RiskFactorKey, float] = {}

    def add(*, node, kind, role, label, qualifier, coord, index, value, source_key,
            representation, shift_kind="absolute"):
        supported = {"ShiftType", "ShiftSize", "ShiftScheme"}
        if kind in {"DISCOUNT_CURVE", "YIELD_CURVE", "DIVIDEND_YIELD"}:
            supported.add("ShiftTenors")
        if kind == "EQUITY_VOLATILITY":
            supported |= {"ShiftExpiries", "ShiftStrikes"}
            if (node.findtext("ShiftStrikes") or "").strip():
                raise UnsupportedInputError("equity volatility sensitivity supports ATM only")
        if {child.tag for child in node} - supported:
            raise UnsupportedInputError(f"unsupported equity {label} shift controls")
        size, typ, scheme = _shift(node)
        if typ != shift_kind or scheme != "forward":
            raise UnsupportedInputError(f"equity {label} requires forward {shift_kind} bumps")
        key = RiskFactorKey(kind, qualifier, coord)
        specs.append(ResolvedShift(
            key, OREFactorLabel(label, qualifier, index), source_key, role, representation,
            "currency_per_unit" if kind == "EQUITY_SPOT" else "decimal",
            currency, "equity", size, typ, scheme))
        base[key] = value
        return key

    today = ql.Date.from_date(asof)

    def axis(label, section, child, attribute, qualifier, kind, axis_name, grid, curve):
        node = _only_child(sens.find(section), child, attribute, qualifier)
        if _tenors(node.findtext("ShiftTenors"), asof, label) != grid:
            raise UnsupportedInputError(f"{label} sensitivity and simulation grids must coincide")
        knots = dict(curve.knots)
        labels, dates = zip(*grid, strict=True)
        if any(day not in knots for day in dates):
            raise UnsupportedInputError(f"{label} grid must bind exact source curve dates")
        keys = tuple(add(
            node=node, kind=kind, role=section, label=label, qualifier=qualifier,
            coord={axis_name: tenor}, index=index, representation="continuous_zero_rate",
            source_key=BuiltNodeKey(f"{curve.curve_id}/{tenor}/continuous-zero"),
            value=ql.InterestRate.impliedRate(1.0 / knots[day], _CLOCK, ql.Continuous,
                                               ql.Annual, today, ql.Date.from_date(day)).rate(),
        ) for index, (tenor, day) in enumerate(zip(labels, dates, strict=True)))
        return EquityCurveAxis(curve, keys, dates)

    pay = axis("DiscountCurve", "DiscountCurves", "DiscountCurve", "ccy", currency,
               "DISCOUNT_CURVE", "pillar", yield_grid, market.pay_curve)
    forecast = axis("YieldCurve", "YieldCurves", "YieldCurve", "name", market.forecast_curve.curve_id,
                    "YIELD_CURVE", "tenor", yield_grid, market.forecast_curve)
    spot = add(node=_only_child(sens.find("EquitySpots"), "EquitySpot", "equity", name),
               kind="EQUITY_SPOT", role="EquityCurves", label="EquitySpot", qualifier=name,
               coord=(), index=0, value=market.spot, source_key=QuoteKey(market.spot_quote),
               representation="spot", shift_kind="relative")
    dividend = axis("DividendYield", "DividendYieldCurves", "DividendYieldCurve", "equity",
                    name, "DIVIDEND_YIELD", "tenor", div_grid, market.dividend_curve)
    vol_node = _only_child(sens.find("EquityVolatilities"), "EquityVolatility", "equity", name)
    if _tenors(vol_node.findtext("ShiftExpiries"), asof, "equity volatility sensitivity") != vol_grid:
        raise UnsupportedInputError("equity vol sensitivity and simulation grids must coincide")
    vol_by_expiry = {
        day: add(node=vol_node, kind="EQUITY_VOLATILITY", role="EquityVolatilities",
                 label="EquityVolatility", qualifier=name, coord={"expiry": tenor, "strike": "ATM"},
                 index=index, value=market.vol, representation="lognormal_volatility",
                 source_key=BuiltNodeKey(f"equity-volatility/{name}/{tenor}/ATM"))
        for index, (tenor, day) in enumerate(vol_grid)
    }
    for trade in source.trades:
        if (any(trade.maturity not in axis.dates for axis in (pay, forecast, dividend))
                or (trade.trade_type == "EquityOption" and trade.maturity not in vol_by_expiry)
                or (trade.premium_date is not None and trade.premium_date not in pay.dates)):
            raise UnsupportedInputError("equity sensitivity requires exact maturity and premium nodes")
    return EquityLinearRisk(market, tuple(specs), MappingProxyType(base), spot, pay, forecast,
                            dividend, MappingProxyType(vol_by_expiry))
