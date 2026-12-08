"""Source-bound rates-node repricing for original ORE MarketRisk inputs."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.adapters.risk_inputs.ore_market import (
    RawPricingSensitivity, _coupon_policy, _verify_layout,
)
from ingot.adapters.risk_inputs.ore_market_risk_pricing import (
    _selected_projection_dependencies, _simulation_market_fingerprint,
)
from ingot.adapters.risk_inputs.ore_sensitivity_market import (
    OREDiscountCurveBump, ORESensitivityMarket, build_ore_sensitivity_market,
    bump_ore_discount_curve, ore_discount_zero_rate,
)
from ingot.adapters.risk_inputs.ore_index_sensitivity_market import (
    OREIndexCurveBump, bump_ore_index_curve, ore_index_zero_rate,
)
from ingot.domain import RunRequest, Swap
from ingot.market import compile_cashflow_specs, evaluate_cashflows
from ingot.market.build import build_market_from_snapshot
from ingot.market_graph.cache import stable_digest
from ingot.pricing import price
from ingot.risk_factors import BuiltNodeKey, RiskFactorKey, RiskFactorRegistry
from ingot.sensitivity.coupon_mode import coupon_mode
from ingot.sensitivity.repricing import ScenarioValuation, reprice_factor_sensitivities
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class MarketRiskRateNodeRepricing:
    """Configured discount/projection node repricing for rates-only trades."""

    pricing: RawPricingSensitivity
    sensitivity_market: ORESensitivityMarket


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
    for shift in specs:
        _verify_layout(shift, registry, layout_version)

    use_at_par = _coupon_policy(path, "useAtParCouponsTrades")
    curves_at_par = _coupon_policy(path, "useAtParCouponsCurves")
    with coupon_mode(curves_at_par):
        snapshot = load_market_snapshot(request, risk_factor_keys=tuple(shift.key for shift in specs))
        source_market = build_market_from_snapshot(request, snapshot)
        sensitivity_market = build_ore_sensitivity_market(
            simulation_market_file, source_market, curve_coupon_mode=curves_at_par,
            required_index_names=_selected_projection_dependencies(request, selected_trades))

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

    def value_market(market) -> float:
        with coupon_mode(use_at_par):
            flows = evaluate_cashflows(request, cashflow_specs, market)
            result = price(request.context, request.portfolio, flows, market)
        missing = set(selected_trades).difference(result.npvs)
        if missing:
            raise UnsupportedSensitivityError(
                f"selected MarketRisk trade {sorted(missing)[0]!r} has no common pricing result")
        return float(sum(result.npvs[item] for item in selected_trades))

    base_npv = value_market(sensitivity_market.market)
    simulation_fingerprint = _simulation_market_fingerprint(simulation_market_file, sensitivity_market)
    base_fingerprint = stable_digest((tuple(sorted(snapshot.source_sha256.items())),
                                      simulation_fingerprint,
                                      tuple(sorted((key.kind, key.qualifier, value)
                                                   for key, value in base_values.items()))))

    def evaluate(factor_values: Mapping[RiskFactorKey, float]) -> ScenarioValuation:
        if dict(factor_values) == base_values:
            return ScenarioValuation(base_npv, base_fingerprint, rebuilt=1)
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
        fingerprint = stable_digest((base_fingerprint,
                                     tuple(sorted((key.kind, key.qualifier, value)
                                                  for key, value in factor_values.items()))))
        return ScenarioValuation(value_market(scenario.market), fingerprint, rebuilt=1)

    scenario_result = reprice_factor_sensitivities(
        shifts=specs, base_values=base_values, compute_gamma=compute_gamma,
        evaluate=evaluate, cross_pairs=cross_pairs,
    )
    return MarketRiskRateNodeRepricing(
        RawPricingSensitivity(request.context.asof, request.context.base_currency,
                              selected_trades, scenario_result), sensitivity_market)


__all__ = ["MarketRiskRateNodeRepricing", "reprice_market_risk_rate_nodes"]
