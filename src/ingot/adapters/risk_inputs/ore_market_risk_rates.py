"""Source-bound rates-node repricing for original ORE MarketRisk inputs."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Mapping, Sequence
from types import MappingProxyType

import QuantLib as ql

from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.market_types import BuiltMarket, ResolvedMarketRole
from ingot.adapters.risk_inputs.ore_market import (
    RawPricingSensitivity, _coupon_policy, _verify_layout,
)
from ingot.adapters.risk_inputs.ore_market_risk_pricing import (
    _bumped_node_state_fingerprint, _node_state_fingerprint,
    _selected_projection_dependencies, _simulation_market_fingerprint,
)
from ingot.adapters.risk_inputs.ore_sensitivity_market import (
    OREDiscountCurveBump, ORESensitivityMarket, build_ore_sensitivity_market,
    bump_ore_discount_curve, ore_discount_zero_rate,
)
from ingot.adapters.risk_inputs.ore_sensitivity_curve_selection import ORESensitivityCurveSelection
from ingot.adapters.risk_inputs.ore_index_sensitivity_market import (
    OREIndexCurveBump, bump_ore_index_curve, ore_index_zero_rate,
)
from ingot.domain import RunRequest, Swap
from ingot.adapters.risk_inputs.ore_par_instruments import resolve_par_instruments, par_quotes_and_pillars
from ingot.market import compile_cashflow_specs
from ingot.market.evaluation import prepare_cashflow_evaluator
from ingot.market.build import build_market_from_snapshot
from ingot.pricing import price
from ingot.risk_factors import BuiltNodeKey, RiskFactorKey, RiskFactorRegistry
from ingot.sensitivity.coupon_mode import coupon_mode
from ingot.sensitivity.repricing import (
    RepricedCrossFactor, RepricedFactor, RepricedScenario, RepricingResult,
    ScenarioValuation, reprice_factor_sensitivities,
)
from ingot.sensitivity.par_conversion import ParJacobian, extract_par_jacobian, convert_zero_to_par
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError


@contextmanager
def _scenario_evaluation_date(asof: date):
    """Hold the common as-of through a repricing batch, then restore caller state."""
    settings = ql.Settings.instance()
    previous = settings.evaluationDate
    effective = ql.Date(asof.day, asof.month, asof.year)
    try:
        settings.evaluationDate = effective
        yield
    finally:
        settings.evaluationDate = previous


@dataclass(frozen=True, slots=True)
class MarketRiskRatesParResult:
    """Selected configured rate par quotes, Jacobian and first-order P&L."""

    base_rates: Mapping[RiskFactorKey, float]
    jacobian: ParJacobian
    delta_pnl: Mapping[RiskFactorKey, float]
    trade_delta_pnl: Mapping[str, Mapping[RiskFactorKey, float]] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class MarketRiskRateNodeRepricing:
    """Configured discount/projection node repricing for rates-only trades."""

    source_market: BuiltMarket
    pricing: RawPricingSensitivity
    sensitivity_market: ORESensitivityMarket
    par: MarketRiskRatesParResult | None = None
    trade_results: Mapping[str, RepricingResult] = MappingProxyType({})


def reprice_market_risk_rate_nodes(
    ore_xml: Path,
    request: RunRequest,
    *,
    shifts: Sequence[ResolvedShift],
    registry: RiskFactorRegistry,
    layout_version: str,
    compute_gamma: bool,
    trade_ids: Sequence[str],
    simulation_market_file: Path,
    cross_pairs: Sequence[tuple[RiskFactorKey, RiskFactorKey]] = (),
    sensitivity_file: Path | None = None,
    align_pillars: bool = False,
    par_sensitivity: bool = False,
    pricing_role: ResolvedMarketRole | None = None,
    curve_selection: ORESensitivityCurveSelection | None = None,
) -> MarketRiskRateNodeRepricing:
    """Reprice selected swaps on configured discount and projection nodes.

    The source snapshot provides curve bindings and clocks. This supports a
    bounded same-currency rates slice; it deliberately does not claim coverage
    for every ORE Swap subtype or cross-currency rates cashflow.
    """
    path = Path(ore_xml)
    specs = tuple(shifts)
    selected_trades = tuple(trade_ids)
    trade_map = {trade.trade_id: trade for trade in request.portfolio}
    missing_trades = set(selected_trades).difference(trade_map)
    duplicate_factors = len({shift.key for shift in specs}) != len(specs)
    if (not specs or any(shift.key.kind not in {"DISCOUNT_CURVE", "INDEX_CURVE"}
                        for shift in specs)
            or not isinstance(registry, RiskFactorRegistry) or not layout_version.strip()
            or not selected_trades or len(set(selected_trades)) != len(selected_trades)
            or duplicate_factors or missing_trades
            or set(trade_map) != set(selected_trades)
            or any(not isinstance(trade_map[item], Swap) for item in selected_trades)):
        raise UnsupportedSensitivityError("selected MarketRisk rates-node scope is incomplete")
    if not isinstance(align_pillars, bool) or not isinstance(par_sensitivity, bool):
        raise UnsupportedSensitivityError("explicit sensitivity alignment and par flags required")
    if par_sensitivity and (len({shift.currency for shift in specs}) != 1 or any(
            shift.kind != "absolute" or shift.scheme != "forward" for shift in specs)):
        raise UnsupportedSensitivityError(
            "bounded par conversion requires single-currency absolute forward shifts")
    for shift in specs:
        _verify_layout(shift, registry, layout_version)

    use_at_par = _coupon_policy(path, "useAtParCouponsTrades")
    curves_at_par = _coupon_policy(path, "useAtParCouponsCurves")
    with coupon_mode(curves_at_par):
        snapshot = load_market_snapshot(
            request, risk_factor_keys=tuple(shift.key for shift in specs), pricing_role=pricing_role)
        source_market = build_market_from_snapshot(request, snapshot)
        discount_dates, index_dates = {}, {}
        instruments = ()
        if align_pillars or par_sensitivity:
            if sensitivity_file is None:
                raise UnsupportedSensitivityError("aligned sensitivity grid requires par instrument config")
            instruments = resolve_par_instruments(
                sensitivity_file, request.conventions_file, specs, source_market.index_overrides)
        if align_pillars:
            _, pillar_dates = par_quotes_and_pillars(instruments, source_market,
                                                    at_par=use_at_par, value=False)
            for instrument in instruments:
                mapping = discount_dates if instrument.key.kind == "DISCOUNT_CURVE" else index_dates
                mapping.setdefault(instrument.key.qualifier, {})[instrument.tenor] = pillar_dates[instrument.key]
        sensitivity_market = build_ore_sensitivity_market(
            simulation_market_file, source_market, curve_coupon_mode=curves_at_par,
            required_index_names=_selected_projection_dependencies(request, selected_trades),
            aligned_discount_dates=discount_dates, aligned_index_dates=index_dates,
            curve_selection=curve_selection)

    shift_tenors: dict[tuple[str, str], tuple[str, ...]] = {}
    base_values: dict[RiskFactorKey, float] = {}
    for shift in specs:
        kind = shift.key.kind
        name = shift.currency if kind == "DISCOUNT_CURVE" else shift.key.qualifier
        coordinate_name = "pillar" if kind == "DISCOUNT_CURVE" else "tenor"
        tenor = shift.key.coordinate_value(coordinate_name)
        expected_role = "DiscountingCurves" if kind == "DISCOUNT_CURVE" else "IndexForwardingCurves"
        if (not name or not tenor or shift.source_role != expected_role
                or shift.representation != "zero_rate" or shift.currency is None):
            raise UnsupportedSensitivityError(
                "selected rates node lacks explicit configured role, currency, or zero-rate coordinate")
        curve_ids = (snapshot.currency_discount_curves if kind == "DISCOUNT_CURVE"
                     else snapshot.index_forward_curves)
        curve_id = curve_ids.get(name)
        expected_node = (f"discount-curve/{curve_id}/{name}/{tenor}" if kind == "DISCOUNT_CURVE"
                         else f"index-curve/{curve_id}/{name}/{tenor}")
        if (not curve_id or not isinstance(shift.source_key, BuiltNodeKey)
                or shift.source_key.value != expected_node):
            raise UnsupportedSensitivityError(
                "selected rates node differs from its source-configured curve identity")
        grid = (sensitivity_market.curve_grids.get(name) if kind == "DISCOUNT_CURVE"
                else sensitivity_market.index_curve_grids.get(name))
        if grid is None or tenor not in grid.tenors:
            raise UnsupportedSensitivityError(
                f"selected ORE {kind.lower()} node does not resolve to its configured simulation grid")
        coordinates = tuple(item.key.coordinate_value(coordinate_name) for item in specs
                            if item.key.kind == kind and
                            (item.currency if kind == "DISCOUNT_CURVE" else item.key.qualifier) == name)
        if not coordinates or any(item is None for item in coordinates):
            raise UnsupportedSensitivityError("selected rates curve has incomplete configured shift tenors")
        shift_tenors[(kind, name)] = tuple(str(item) for item in coordinates)
        base_values[shift.key] = (
            ore_discount_zero_rate(sensitivity_market, name, tenor)
            if kind == "DISCOUNT_CURVE" else ore_index_zero_rate(sensitivity_market, name, tenor))

    cashflow_specs = compile_cashflow_specs(
        request, index_overrides=sensitivity_market.market.index_overrides)

    evaluate_market_cashflows = prepare_cashflow_evaluator(request, cashflow_specs)

    scenario_trade_npvs: dict[tuple, Mapping[str, float]] = {}

    def state_signature(values):
        return tuple(sorted(values.items(), key=lambda row: repr(row[0])))

    def value_market(market, factor_values) -> float:
        try:
            with coupon_mode(use_at_par):
                flows = evaluate_market_cashflows(market)
                result = price(request.context, request.portfolio, flows, market)
        except RuntimeError as exc:
            if (curve_selection is not None
                    and curve_selection.interpolation == "LinearZero"
                    and "past max curve time" in str(exc)):
                raise UnsupportedSensitivityError(
                    "grid-bounded LinearZero request needs a cashflow date beyond a configured curve node") from exc
            raise
        missing = set(selected_trades).difference(result.npvs)
        if missing:
            raise UnsupportedSensitivityError(
                f"selected MarketRisk trade {sorted(missing)[0]!r} has no common pricing result")
        per_trade = {item: float(result.npvs[item]) for item in selected_trades}
        scenario_trade_npvs[state_signature(factor_values)] = per_trade
        return float(sum(per_trade.values()))

    def scenario_state(factor_values: Mapping[RiskFactorKey, float]) -> ORESensitivityMarket:
        scenario = sensitivity_market
        for shift in specs:
            old = base_values[shift.key]
            new = factor_values[shift.key]
            difference = new - old
            if difference == 0.0:
                continue
            direction = "up" if difference > 0 else "down"
            kind = shift.key.kind
            name = shift.currency if kind == "DISCOUNT_CURVE" else shift.key.qualifier
            coordinate_name = "pillar" if kind == "DISCOUNT_CURVE" else "tenor"
            bump_size = abs(difference) / abs(old) if shift.kind == "relative" else abs(difference)
            if kind == "DISCOUNT_CURVE":
                scenario = bump_ore_discount_curve(scenario, OREDiscountCurveBump(
                    name or "", shift.key.coordinate_value(coordinate_name) or "",
                    shift_tenors[(kind, name or "")], bump_size, shift.kind, direction))
            else:
                scenario = bump_ore_index_curve(scenario, OREIndexCurveBump(
                    name or "", shift.key.coordinate_value(coordinate_name) or "",
                    shift_tenors[(kind, name or "")], bump_size, shift.kind, direction))
        return scenario

    def evaluate(factor_values: Mapping[RiskFactorKey, float]) -> ScenarioValuation:
        if dict(factor_values) == base_values:
            return ScenarioValuation(base_npv, base_fingerprint, rebuilt=1)
        scenario = scenario_state(factor_values)
        fingerprint = _bumped_node_state_fingerprint(
            factor_values, base_values=base_values, base_fingerprint=base_fingerprint)
        return ScenarioValuation(value_market(scenario.market, factor_values), fingerprint, rebuilt=1)

    # Every scenario shares the request as-of. Keep nested same-date assignments
    # from notifying QuantLib observers thousands of times per request.
    with _scenario_evaluation_date(request.context.asof):
        base_npv = value_market(sensitivity_market.market, base_values)
        simulation_fingerprint = _simulation_market_fingerprint(simulation_market_file, sensitivity_market)
        base_fingerprint = _node_state_fingerprint(
            base_values, context=(tuple(sorted(snapshot.source_sha256.items())), simulation_fingerprint))
        scenario_result = reprice_factor_sensitivities(
            shifts=specs, base_values=base_values, compute_gamma=compute_gamma,
            evaluate=evaluate, cross_pairs=cross_pairs,
        )
    trade_results = _split_trade_repricing(scenario_result, scenario_trade_npvs, base_values, selected_trades)
    par_result = None
    if par_sensitivity:
        selected = snapshot.selected_market_role

        def par_quotes(nodes: Mapping[RiskFactorKey, float]) -> Mapping[RiskFactorKey, float]:
            try:
                values, _ = par_quotes_and_pillars(
                    instruments, scenario_state(nodes).market, at_par=use_at_par)
            except RuntimeError as exc:
                if (curve_selection is not None
                        and curve_selection.interpolation == "LinearZero"
                        and "past max curve time" in str(exc)):
                    raise UnsupportedSensitivityError(
                        "grid-bounded LinearZero par helper needs a date beyond a configured curve node") from exc
                raise
            return values

        keys = tuple(base_values)
        raw_shifts = {factor.shift.key: factor.actual_shift for factor in scenario_result.factors}
        par_shifts = {factor.shift.key: factor.target_shift for factor in scenario_result.factors}
        zero_pnl = {factor.shift.key: factor.delta_pnl for factor in scenario_result.factors}
        with _scenario_evaluation_date(request.context.asof):
            jacobian = extract_par_jacobian(
                base_values, keys, raw_shifts, par_quotes, registry,
                selected_market=selected, difference_scheme="forward")
            pnl = convert_zero_to_par(jacobian, registry, zero_pnl, raw_shifts, par_shifts,
                                      selected_market=selected)
            trade_pnl = {}
            for trade_id, trade_result in trade_results.items():
                trade_raw = {factor.shift.key: factor.actual_shift for factor in trade_result.factors}
                trade_target = {factor.shift.key: factor.target_shift for factor in trade_result.factors}
                trade_zero = {factor.shift.key: factor.delta_pnl for factor in trade_result.factors}
                trade_pnl[trade_id] = MappingProxyType(convert_zero_to_par(
                    jacobian, registry, trade_zero, trade_raw, trade_target, selected_market=selected))
            par_result = MarketRiskRatesParResult(
                MappingProxyType(dict(par_quotes(base_values))), jacobian, MappingProxyType(pnl),
                MappingProxyType(trade_pnl))
    return MarketRiskRateNodeRepricing(
        source_market,
        RawPricingSensitivity(request.context.asof, request.context.base_currency,
                              selected_trades, scenario_result), sensitivity_market, par_result,
        MappingProxyType(trade_results))


def _split_trade_repricing(aggregate, scenario_npvs, base_values, trade_ids):
    """Split one shared portfolio valuation into trade-keyed report results."""
    signature = lambda values: tuple(sorted(values.items(), key=lambda row: repr(row[0])))
    factors = {factor.shift.key: factor for factor in aggregate.factors}
    by_state = {}
    for scenario in aggregate.scenarios:
        values = dict(base_values)
        direction = -1.0 if scenario.direction == "down" else 1.0
        for key in scenario.factors:
            values[key] += direction * factors[key].actual_shift
        by_state[(scenario.factors, scenario.direction)] = scenario_npvs[signature(values)]

    output = {}
    for trade_id in trade_ids:
        base_npv = scenario_npvs[signature(base_values)][trade_id]
        trade_factors = []
        for factor in aggregate.factors:
            up = by_state[((factor.shift.key,), "up")][trade_id]
            down = by_state.get(((factor.shift.key,), "down"), {}).get(trade_id)
            if factor.shift.scheme == "forward":
                delta = up - base_npv
            elif factor.shift.scheme == "backward":
                assert down is not None
                delta = base_npv - down
            else:
                assert down is not None
                delta = (up - down) / 2
            scale = factor.target_shift / factor.actual_shift
            gamma = None if factor.gamma_pnl is None else (up - 2 * base_npv + down) * scale ** 2
            trade_factors.append(RepricedFactor(factor.shift, factor.actual_shift, factor.target_shift,
                                                delta * scale, gamma))
        trade_scenarios = []
        for scenario in aggregate.scenarios:
            npv = by_state[(scenario.factors, scenario.direction)][trade_id]
            trade_scenarios.append(RepricedScenario(scenario.factors, scenario.direction, npv,
                                                    scenario.fingerprint, scenario.rebuilt, scenario.reused))
        crosses = []
        for cross in aggregate.crosses:
            joint = by_state[(cross.factors, "joint_up")][trade_id]
            first = by_state[((cross.factors[0],), "up")][trade_id]
            second = by_state[((cross.factors[1],), "up")][trade_id]
            value = joint - first - second + base_npv
            scale = (cross.target_shifts[0] / cross.actual_shifts[0]
                     * cross.target_shifts[1] / cross.actual_shifts[1])
            crosses.append(RepricedCrossFactor(cross.factors, cross.actual_shifts,
                                               cross.target_shifts, value * scale))
        output[trade_id] = RepricingResult(base_npv, tuple(trade_factors), tuple(trade_scenarios),
                                           aggregate.valuation_mode, tuple(crosses))
    return output


__all__ = ["MarketRiskRateNodeRepricing", "MarketRiskRatesParResult",
           "reprice_market_risk_rate_nodes"]
