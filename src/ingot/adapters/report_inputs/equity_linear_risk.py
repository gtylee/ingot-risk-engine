"""Resolve and reprice the exact aligned equity sensitivity axes."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.report_inputs.equity_linear_market import EquityLinearMarket, _CLOCK, _tenors
from ingot.adapters.report_inputs.equity_linear_source import _fields, _text_fields
from ingot.adapters.risk_inputs.ore_equity_risk_nodes import _shift
from ingot.errors import UnsupportedInputError
from ingot.market.native_inputs import DatedCurve
from ingot.risk_factors import BuiltNodeKey, OREFactorLabel, QuoteKey, RiskFactorKey
from ingot.sensitivity.types import ResolvedShift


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
        if (node.findtext("ShiftType") != shift_kind.title()
                or node.findtext("ShiftScheme") not in {None, "Forward"}):
            raise UnsupportedInputError(f"equity {label} requires native forward {shift_kind} spelling")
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
