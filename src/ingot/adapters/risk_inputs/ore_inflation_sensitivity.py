"""Original ORE sensitivity grid for CPI/YY swaps; direct risk only.

The shared rates/FX scenario market supplies nominal grids and aligned par
pillars. Inflation rate nodes remain explicit, unseasonalised built nodes,
never confused with par inflation quotes. Par conversion and cross-gamma
publication are deliberately left to the portfolio sensitivity orchestrator.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from math import fsum, isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.ore_inflation_market import (
    SourceInflationPortfolio, SourceInflationSwap, _parameters, _typed_curve,
    build_source_inflation_portfolio,
)
from ingot.adapters.risk_inputs.ore_par_instruments import (
    par_controls, par_quotes_and_pillars, resolve_par_instruments,
)
from ingot.adapters.risk_inputs.ore_sensitivity_market import (
    OREDiscountCurveBump, ORESensitivityMarket, build_ore_sensitivity_market,
    bump_ore_discount_curve,
)
from ingot.adapters.risk_inputs.ore_index_sensitivity_market import (
    OREIndexCurveBump, bump_ore_index_curve,
)
from ingot.adapters.ore_swap_portfolio import _text
from ingot.adapters.source_binding import bind_source_file
from ingot.cashflows.schedules import _calendar, _convention
from ingot.conventions.daycounts import day_counter
from ingot.errors import UnsupportedInputError
from ingot.market.native_inputs import DatedCurve
from ingot.market_builders.curve_nodes import DiscountCurveNodes
from ingot.market_builders.inflation_scenarios import InflationRiskGrid, sample_inflation_risk_grid
from ingot.market_types import BuiltMarket
from ingot.products.inflation_swap import _inflation_cashflows
from ingot.risk_factors import RiskFactorKey, BuiltNodeKey, OREFactorLabel
from ingot.sensitivity.types import ResolvedShift


@dataclass(frozen=True, slots=True)
class InflationShift:
    family: str
    name: str
    tenors: tuple[str, ...]
    size: float
    kind: str
    scheme: str


@dataclass(frozen=True, slots=True)
class InflationRiskRow:
    trade_id: str
    factor: str
    base_npv: float
    shift_size: float
    up_npv: float
    down_npv: float
    delta: float
    gamma: float


@dataclass(frozen=True, slots=True)
class SourceInflationRiskMarket:
    portfolio: SourceInflationPortfolio
    nominal: ORESensitivityMarket
    inflation_grids: Mapping[str, InflationRiskGrid]
    shifts: tuple[InflationShift, ...]
    aligned_pillars: bool
    source_hashes: Mapping[str, str]

    def __post_init__(self):
        for field in ("inflation_grids", "source_hashes"):
            object.__setattr__(self, field, MappingProxyType(dict(getattr(self, field))))

    def scenario_trade(self, trade: SourceInflationSwap, *,
                       nominal: ORESensitivityMarket | None = None,
                       inflation_curve=None, fx: float | None = None) -> SourceInflationSwap:
        """Bind an original inflation contract to an explicitly shifted scenario."""
        state = (nominal or self.nominal).market
        marker = trade.market.provenance + ":scenario"
        market = replace(
            trade.market,
            discount_curve=_typed_curve(trade.market.discount_curve.curve_id,
                                         state.discount_curves[trade.contract.currency], marker),
            projection_curve=_typed_curve(trade.market.projection_curve.curve_id,
                                           state.forwarding_curves[trade.market.projection_index], marker),
            inflation_curve=inflation_curve or self.inflation_grids[trade.market.inflation_curve.curve_id].curve,
        )
        return replace(trade, market=market, local_to_base_fx=trade.local_to_base_fx if fx is None else fx)


_SECTIONS = {
    "DiscountCurve": ("DiscountCurves", "DiscountCurve", "ccy"),
    "IndexCurve": ("IndexCurves", "IndexCurve", "index"),
    "ZeroInflationCurve": ("ZeroInflationIndexCurves", "ZeroInflationIndexCurve", "index"),
    "YoYInflationCurve": ("YYInflationIndexCurves", "YYInflationIndexCurve", "index"),
    "FXSpot": ("FxSpots", "FxSpot", "ccypair"),
}


def _shift_node(root, family, name):
    section, tag, attr = _SECTIONS[family]
    nodes = [n for n in root.findall(f"./{section}/{tag}") if n.get(attr) == name]
    if len(nodes) != 1:
        raise UnsupportedInputError(f"missing or duplicate {family} shift for {name!r}")
    return nodes[0]


def _resolve_shift(root, family, name, template):
    node = _shift_node(root, family, name)
    def select(tag, default=None):
        rows = node.findall(tag)
        selected = [n for n in rows if n.get("key") == template] if template else []
        if not selected:
            selected = [n for n in rows if n.get("key") is None]
        if len(selected) > 1 or not selected and default is None:
            raise UnsupportedInputError(f"missing or duplicate shift {tag} for {name!r}")
        return selected[0].text.strip() if selected else default
    kind, scheme = select("ShiftType").casefold(), select("ShiftScheme", "Forward").casefold()
    size = float(select("ShiftSize"))
    tenors = ("spot",) if family == "FXSpot" else tuple(
        t.strip() for t in _text(node, "ShiftTenors").split(","))
    if (kind not in ({"absolute", "relative"} if family == "FXSpot" else {"absolute"})
            or scheme != "forward" or not isfinite(size) or size <= 0 or not tenors
            or len(set(tenors)) != len(tenors)
            or any(not t for t in tenors)):
        raise UnsupportedInputError("inflation direct risk requires forward absolute curve shifts")
    return InflationShift(family, name, tenors, size, kind, scheme)


def _nominal_ql(curve: DatedCurve):
    dates, discounts = zip(*curve.knots)
    return DiscountCurveNodes(dates, discounts).to_quantlib(
        day_counter(curve.day_count), extrapolate=curve.extrapolate)


def _aligned_inflation_dates(curve, node, conventions, tenors):
    """Resolve the supported ZIS/YYS par-alignment maturity dates."""
    par = node.find("ParConversion")
    if par is None:
        raise UnsupportedInputError("aligned inflation grid requires par instruments")
    instrument = "ZIS" if curve.kind == "ZC" else "YYS"
    instruments = tuple(x.strip() for x in _text(par, "Instruments").split(","))
    candidates = [c.text.strip() for c in par.findall("./Conventions/Convention")
                  if c.get("id") == instrument]
    if instruments != (instrument,) * len(tenors) or len(candidates) != 1:
        raise UnsupportedInputError("aligned inflation supports only ZIS/YYS source par helpers")
    configs = [c for c in conventions.findall("InflationSwap") if c.findtext("Id") == candidates[0]]
    if len(configs) != 1:
        raise UnsupportedInputError("unresolved inflation par convention")
    conv = configs[0]
    supported = {"Id", "Index", "DayCounter", "FixCalendar", "FixConvention",
                 "ObservationLag", "Interpolated", "AdjustInflationObservationDates",
                 "InflationCalendar", "InflationConvention"}
    if (any(child.tag not in supported for child in conv) or _text(conv, "Index") != curve.index_name
            or (conv.findtext("AdjustInflationObservationDates") or "false").strip().casefold()
            not in {"false", "n", "0"}):
        raise UnsupportedInputError("inflation par helper requires simple maturity alignment")
    cal = _calendar(_text(conv, "InflationCalendar"))
    bdc = _convention(_text(conv, "InflationConvention"))
    if curve.kind == "YY" and (cal != _calendar(_text(conv, "FixCalendar"))
                                or bdc != _convention(_text(conv, "FixConvention"))):
        raise UnsupportedInputError("YY aligned fixed and inflation calendars must agree")
    # The final fixing occurs before maturity for these positive-lag
    # instruments; latest-relevant date is their adjusted last payment.
    asof = ql.Date.from_date(curve.asof)
    return tuple(cal.adjust(asof + ql.Period(t), bdc).to_date() for t in tenors)


def build_source_inflation_risk_market(ore_xml: Path) -> SourceInflationRiskMarket:
    portfolio = build_source_inflation_portfolio(ore_xml, market_role="sensitivity")
    run = bind_source_file(Path(ore_xml), "ORE run")
    root = ET.fromstring(run.contents)
    setup = _parameters(root.find("Setup"))
    case_root = run.path.parent.parent if run.path.parent.name.lower() == "input" else run.path.parent
    input_dir = (case_root / setup.get("inputPath", "Input")).resolve()
    risk = _parameters(root.find("./Analytics/Analytic[@type='sensitivity']"))
    _, align = par_controls(risk)
    simulation = bind_source_file(input_dir / risk["marketConfigFile"], "simulation market")
    sensitivity = bind_source_file(input_dir / risk["sensitivityConfigFile"], "sensitivity definition")
    conventions = bind_source_file(input_dir / setup["conventionsFile"], "conventions")
    sim, sens, conv = map(lambda source: ET.fromstring(source.contents),
                          (simulation, sensitivity, conventions))
    if (run.sha256 != portfolio.source_hashes["ore_xml"]
            or conventions.sha256 != portfolio.source_hashes["conventionsFile"]):
        raise UnsupportedInputError("inflation source changed before sensitivity market construction")
    if sim.findtext("./Market/BaseCurrency") != portfolio.base_currency:
        raise UnsupportedInputError("inflation sensitivity base currency differs from source NPV currency")
    if (sens.findtext("UseSpreadedTermStructures") or "false").strip().casefold() not in {"n", "false", "0"}:
        raise UnsupportedInputError("spreaded inflation sensitivity curves are unsupported")
    engines_file = bind_source_file(input_dir / risk.get("pricingEnginesFile", setup["pricingEnginesFile"]), "risk engines")
    engines = [x for x in ET.fromstring(engines_file.contents).findall("Product") if x.get("type") == "Swap"]
    if (len(engines) != 1 or engines[0].findtext("Model") != "DiscountedCashflows"
            or engines[0].findtext("Engine") != "DiscountingSwapEngine"):
        raise UnsupportedInputError("inflation risk requires discounted swap engines")
    template = engines[0].findtext("./EngineParameters/Parameter[@name='SensitivityTemplate']")
    discount, forwarding, fixings, shifts, direct_fx = {}, {}, {}, {}, {}
    for trade in portfolio.trades:
        market = trade.market
        discount[trade.contract.currency] = _nominal_ql(market.discount_curve)
        forwarding[market.projection_index] = _nominal_ql(market.projection_curve)
        fixings.update(market.nominal_fixings)
        pairs = [("DiscountCurve", trade.contract.currency), ("IndexCurve", market.projection_index)]
        infl = market.inflation_curve
        pairs.append(("ZeroInflationCurve" if infl.kind == "ZC" else "YoYInflationCurve", infl.index_name))
        if trade.contract.currency != trade.base_currency:
            direct_fx[(trade.contract.currency, trade.base_currency)] = trade.local_to_base_fx
            pairs.append(("FXSpot", trade.contract.currency + trade.base_currency))
        for family, name in pairs:
            shifts[(family, name)] = _resolve_shift(sens, family, name, template)
    source_market = BuiltMarket(portfolio.asof, portfolio.base_currency,
                                discount, forwarding, direct_fx, fixings, {})
    shift_specs = []
    for (family, name), shift in shifts.items():
        if family not in {"DiscountCurve", "IndexCurve"}:
            continue
        is_discount = family == "DiscountCurve"
        currency = name if is_discount else next(t.contract.currency for t in portfolio.trades
                                                  if t.market.projection_index == name)
        for position, tenor in enumerate(shift.tenors):
            key = RiskFactorKey("DISCOUNT_CURVE" if is_discount else "INDEX_CURVE", name,
                                {"pillar" if is_discount else "tenor": tenor})
            shift_specs.append(ResolvedShift(
                key, OREFactorLabel(family, name, position),
                BuiltNodeKey(f"{family}/{name}/{tenor}"),
                "DiscountingCurves" if is_discount else "IndexForwardingCurves",
                "zero_rate", "decimal", currency, "interest_rate",
                shift.size, shift.kind, shift.scheme,
            ))
    aligned_discount, aligned_index = {}, {}
    if align:
        instruments = resolve_par_instruments(sensitivity.path, conventions.path, shift_specs, {},
                                              base_currency=portfolio.base_currency)
        policy = portfolio.trades[0].market.use_at_par_coupons_trades
        _, pillars = par_quotes_and_pillars(instruments, source_market, at_par=policy, value=False)
        for spec in instruments:
            destination = aligned_discount if spec.key.kind == "DISCOUNT_CURVE" else aligned_index
            destination.setdefault(spec.key.qualifier, {})[spec.tenor] = pillars[spec.key]
    nominal = build_ore_sensitivity_market(
        simulation.path, source_market, curve_coupon_mode=True, required_index_names=tuple(forwarding),
        aligned_discount_dates=aligned_discount, aligned_index_dates=aligned_index)
    grids = {}
    for trade in portfolio.trades:
        curve = trade.market.inflation_curve
        family = "ZeroInflationCurve" if curve.kind == "ZC" else "YoYInflationCurve"
        section = _SECTIONS[family][0]
        shift = shifts[family, curve.index_name]
        config = sim.find(f"./Market/{section}")
        if config is None or curve.index_name not in tuple(n.text.strip() for n in config.findall("./Names/Name")):
            raise UnsupportedInputError("inflation index is not present in source simulation grid")
        if align:
            dates = _aligned_inflation_dates(curve, _shift_node(sens, family, curve.index_name), conv, shift.tenors)
        else:
            tenors = tuple(t.strip() for t in _text(config, "Tenors").split(","))
            if tenors != shift.tenors:
                raise UnsupportedInputError("unaligned inflation shift and simulation grids must coincide")
            dates = tuple((ql.Date.from_date(curve.asof) + ql.Period(t)).to_date() for t in tenors)
        grids[curve.curve_id] = sample_inflation_risk_grid(curve, shift.tenors, dates, aligned=align)
    hashes = {**portfolio.source_hashes, "simulation": simulation.sha256,
              "sensitivity": sensitivity.sha256, "risk_engines": engines_file.sha256}
    for source in (simulation, sensitivity, conventions, engines_file):
        if bind_source_file(source.path, "risk source").sha256 != source.sha256:
            raise UnsupportedInputError("inflation risk source changed during construction")
    return SourceInflationRiskMarket(portfolio, nominal, grids, tuple(shifts.values()), align, hashes)


def price_source_inflation_direct_risk(state: SourceInflationRiskMarket) -> tuple[InflationRiskRow, ...]:
    """Direct one-factor up/down scenarios; no par-converted or cross-gamma rows."""
    rows = []
    for trade in state.portfolio.trades:
        base_trade = state.scenario_trade(trade)
        base_price = base_trade.price()
        base = base_price.npv * base_trade.local_to_base_fx
        nominal_npv = fsum(row.signed_npv for row in base_price.cashflows if row.flow_type != "Inflation")
        curve = trade.market.inflation_curve
        inflation_family = "ZeroInflationCurve" if curve.kind == "ZC" else "YoYInflationCurve"
        relevant = {("DiscountCurve", trade.contract.currency),
                    ("IndexCurve", trade.market.projection_index), (inflation_family, curve.index_name)}
        if trade.contract.currency != trade.base_currency:
            relevant.add(("FXSpot", trade.contract.currency + trade.base_currency))
        for shift in state.shifts:
            if (shift.family, shift.name) not in relevant:
                continue
            for i, tenor in enumerate(shift.tenors):
                scenario = []
                for direction in ("up", "down"):
                    signed = shift.size if direction == "up" else -shift.size
                    bumped_size = shift.size
                    if shift.family == "DiscountCurve":
                        market = bump_ore_discount_curve(state.nominal, OREDiscountCurveBump(
                            shift.name, tenor, shift.tenors, shift.size, shift.kind, direction))
                        candidate = state.scenario_trade(trade, nominal=market)
                    elif shift.family == "IndexCurve":
                        market = bump_ore_index_curve(state.nominal, OREIndexCurveBump(
                            shift.name, tenor, shift.tenors, shift.size, shift.kind, direction))
                        candidate = state.scenario_trade(trade, nominal=market)
                    elif shift.family == "FXSpot":
                        fx = trade.local_to_base_fx
                        bumped_size = shift.size * fx if shift.kind == "relative" else shift.size
                        if fx + bumped_size * (1 if direction == "up" else -1) <= 0:
                            raise UnsupportedInputError("FX risk node must remain positive")
                        candidate = state.scenario_trade(
                            trade, fx=fx + bumped_size * (1 if direction == "up" else -1))
                    else:
                        bumped = state.inflation_grids[curve.curve_id].bump(tenor, signed)
                        candidate = state.scenario_trade(trade, inflation_curve=bumped)
                    # An inflation-only shift changes neither floating
                    # cashflows nor their discounting. FX conversion does not
                    # alter the local swap value. Reuse those base results.
                    if shift.family == "FXSpot":
                        local = base_price.npv
                    elif shift.family == inflation_family:
                        local = nominal_npv + fsum(
                            row.signed_npv for row in _inflation_cashflows(candidate.contract, candidate.market))
                    else:
                        local = candidate.price().npv
                    scenario.append(local * candidate.local_to_base_fx)
                rows.append(InflationRiskRow(
                    trade.contract.trade_id, f"{shift.family}/{shift.name}/{i}/{tenor}",
                    base, bumped_size, scenario[0], scenario[1],
                    scenario[0] - base, scenario[0] + scenario[1] - 2 * base,
                ))
    return tuple(rows)
