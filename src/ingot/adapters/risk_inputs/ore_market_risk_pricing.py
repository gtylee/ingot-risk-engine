"""Source-bound raw repricing for the selected FX-forward MarketRisk slice."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Sequence

from ingot.adapters.risk_inputs.ore_cross_currency_market import (
    CrossCurrencyMarketEvidence, build_market_risk_cross_currency_market,
)
from ingot.adapters.risk_inputs.ore_market import (
    RawPricingSensitivity, _coupon_policy, _verify_layout,
)
from ingot.adapters.risk_inputs.ore_sensitivity_market import (
    OREDiscountCurveBump, OREFxSpotBump, ORESensitivityMarket,
    build_ore_sensitivity_market, bump_ore_discount_curve, bump_ore_fx_spot,
    ore_discount_zero_rate,
)
from ingot.domain import CapFloorTrade, FXForward, RunRequest, Swap
from ingot.market import compile_cashflow_specs, evaluate_cashflows
from ingot.pricing import price
from ingot.risk_factors import BuiltNodeKey, RiskFactorKey, RiskFactorRegistry
from ingot.sensitivity.coupon_mode import coupon_mode
from ingot.sensitivity.fx_spot import FxSpotNodeBinding
from ingot.sensitivity.repricing import ScenarioValuation, reprice_factor_sensitivities
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError
from ingot.market_graph.cache import stable_digest


@dataclass(frozen=True, slots=True)
class MarketRiskRawRepricing:
    pricing: RawPricingSensitivity
    curve_evidence: CrossCurrencyMarketEvidence
    fx_bindings: Mapping[RiskFactorKey, FxSpotNodeBinding]
    sensitivity_market: ORESensitivityMarket


@dataclass(frozen=True, slots=True)
class MarketRiskNodeRepricing:
    """ORE simulation-market node repricing for selected source trades."""

    pricing: RawPricingSensitivity
    curve_evidence: CrossCurrencyMarketEvidence
    fx_bindings: Mapping[RiskFactorKey, FxSpotNodeBinding]
    sensitivity_market: ORESensitivityMarket


def _selected_projection_dependencies(request: RunRequest,
                                      trade_ids: Sequence[str]) -> tuple[str, ...]:
    selected_ids = set(trade_ids)
    trades = {trade.trade_id: trade for trade in request.portfolio
              if trade.trade_id in selected_ids}
    missing = selected_ids.difference(trades)
    if missing:
        raise UnsupportedSensitivityError(
            f"selected MarketRisk trade {sorted(missing)[0]!r} is absent from the request")
    indices = set()
    for trade in trades.values():
        if isinstance(trade, Swap):
            indices.update(leg.index for leg in trade.legs
                           if leg.leg_type == "float" and leg.index)
        elif isinstance(trade, CapFloorTrade):
            indices.add(trade.index)
    return tuple(sorted(indices))


def _simulation_market_fingerprint(simulation_market_file: Path,
                                   state: ORESensitivityMarket) -> str:
    """Identify the simulation XML and the exact resolved grids used to value."""
    try:
        xml_hash = sha256(Path(simulation_market_file).read_bytes()).hexdigest()
    except OSError as exc:
        raise UnsupportedSensitivityError("ORE simulation-market fingerprint cannot be read") from exc
    discount_grids = tuple(
        (name, grid.tenors, tuple(day.ISO() for day in grid.dates), grid.times,
         grid.discounts, grid.day_counter.name(), grid.allows_extrapolation)
        for name, grid in sorted(state.curve_grids.items())
    )
    index_grids = tuple(
        (name, grid.tenors, tuple(day.ISO() for day in grid.dates), grid.times,
         grid.discounts, grid.day_counter.name(), grid.fixing_calendar.name(),
         grid.allows_extrapolation)
        for name, grid in sorted(state.index_curve_grids.items())
    )
    return stable_digest((xml_hash, state.extrapolation, discount_grids, index_grids))


def _node_state_fingerprint(factor_values: Mapping[RiskFactorKey, float], *,
                            context: tuple[object, ...]) -> str:
    """Identify typed nodes (a complete base or named changes to that base)."""
    nodes = tuple(sorted((key.sort_key, value) for key, value in factor_values.items()))
    return stable_digest(("ore-market-risk-node-state-v2", context, nodes))


def _bumped_node_state_fingerprint(factor_values: Mapping[RiskFactorKey, float], *,
                                   base_values: Mapping[RiskFactorKey, float],
                                   base_fingerprint: str) -> str:
    # The base receipt already identifies every unchanged node, including its
    # coordinate. Serialize only exact changed values, not each full base map.
    changes = {key: value for key, value in factor_values.items() if value != base_values[key]}
    return _node_state_fingerprint(changes, context=(base_fingerprint,))


def reprice_market_risk_cross_currency_scope(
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
) -> MarketRiskRawRepricing:
    """Rebuild the selected configured curve for base and each raw FX state."""
    path = Path(ore_xml)
    specs = tuple(shifts)
    selected_trades = tuple(trade_ids)
    if (not specs or any(shift.key.kind != "FX_SPOT" for shift in specs)
            or not isinstance(registry, RiskFactorRegistry)
            or not layout_version.strip() or not selected_trades
            or len(specs) != 1 or cross_pairs):
        raise UnsupportedSensitivityError("selected MarketRisk raw repricing scope is incomplete")
    for shift in specs:
        _verify_layout(shift, registry, layout_version)

    use_at_par = _coupon_policy(path, "useAtParCouponsTrades")
    curves_at_par = _coupon_policy(path, "useAtParCouponsCurves")
    with coupon_mode(curves_at_par):
        base_market = build_market_risk_cross_currency_market(
            path, request, specs)
    sensitivity_market = build_ore_sensitivity_market(
        simulation_market_file, base_market.market,
        curve_coupon_mode=curves_at_par,
        required_index_names=_selected_projection_dependencies(request, selected_trades))
    raw_quotes = dict(base_market.risk_snapshot.quote_values)
    cashflow_specs = compile_cashflow_specs(
        request, index_overrides=base_market.market.index_overrides)

    def value_market(built) -> float:
        with coupon_mode(use_at_par):
            flows = evaluate_cashflows(request, cashflow_specs, built.market)
            result = price(request.context, request.portfolio, flows, built.market)
        values = result.npvs
        missing = set(selected_trades).difference(values)
        if missing:
            raise UnsupportedSensitivityError(
                f"selected MarketRisk trade {sorted(missing)[0]!r} has no common pricing result")
        return float(sum(values[item] for item in selected_trades))

    base_npv = value_market(base_market)
    if len(base_market.curve_evidences) != 1:
        raise UnsupportedSensitivityError("single-pair risk diagnostic requires exactly one cross-currency curve")
    curve_evidence, = base_market.curve_evidences
    fx_bindings = base_market.fx_bindings
    source_hashes = tuple(sorted(base_market.risk_snapshot.source_sha256.items()))
    binding_identity = tuple(sorted(
        (key.kind, key.qualifier, binding.source_key.value, binding.orientation.value)
        for key, binding in fx_bindings.items()))
    del base_market

    source_ids = {key: binding.source_key.value for key, binding in fx_bindings.items()}
    base_quotes = {
        shift.key: fx_bindings[shift.key].node_value_from_source(raw_quotes[source_ids[shift.key]])
        for shift in specs
    }
    base_fingerprint = stable_digest((source_hashes, binding_identity,
                                      tuple(sorted(raw_quotes.items())),
                                      curve_evidence.curve_id))

    def evaluate(factor_values: Mapping[RiskFactorKey, float]) -> ScenarioValuation:
        if dict(factor_values) == base_quotes:
            return ScenarioValuation(base_npv, base_fingerprint, rebuilt=1)
        scenario_quotes = dict(raw_quotes)
        for key, node_value in factor_values.items():
            binding = fx_bindings.get(key)
            if binding is None:
                raise UnsupportedSensitivityError("bumped FX node has no selected source mapping")
            try:
                scenario_quotes[binding.source_key.value] = binding.source_value_from_node(node_value)
            except ValueError as exc:
                raise UnsupportedSensitivityError("bumped FX node maps to an invalid raw quote") from exc
        with coupon_mode(curves_at_par):
            built = build_market_risk_cross_currency_market(
                path, request, specs, scenario_quotes)
        scenario_npv = value_market(built)
        fingerprint = stable_digest((source_hashes, binding_identity,
                                     tuple(sorted(scenario_quotes.items())),
                                     curve_evidence.curve_id))
        return ScenarioValuation(scenario_npv, fingerprint, rebuilt=1)
    scenario_result = reprice_factor_sensitivities(
        shifts=specs, base_values=base_quotes, compute_gamma=compute_gamma,
        evaluate=evaluate, cross_pairs=(),
    )
    return MarketRiskRawRepricing(
        RawPricingSensitivity(request.context.asof, request.context.base_currency,
                              selected_trades, scenario_result),
        curve_evidence, MappingProxyType(dict(fx_bindings)), sensitivity_market,
    )


def reprice_market_risk_simulation_nodes(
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
) -> MarketRiskNodeRepricing:
    """Bump selected ORE discount/FX nodes and price on its rebuilt sim market."""
    path = Path(ore_xml)
    specs = tuple(shifts)
    selected_trades = tuple(trade_ids)
    fx_specs = tuple(shift for shift in specs if shift.key.kind == "FX_SPOT")
    if (not specs or any(shift.key.kind not in {"DISCOUNT_CURVE", "FX_SPOT"} for shift in specs)
            or not fx_specs or not isinstance(registry, RiskFactorRegistry)
            or not layout_version.strip() or not selected_trades
            or any(not isinstance(trade, FXForward) for trade in request.portfolio)):
        raise UnsupportedSensitivityError("selected MarketRisk simulation-node scope is incomplete")
    for shift in specs:
        _verify_layout(shift, registry, layout_version)

    use_at_par = _coupon_policy(path, "useAtParCouponsTrades")
    curves_at_par = _coupon_policy(path, "useAtParCouponsCurves")
    with coupon_mode(curves_at_par):
        base_market = build_market_risk_cross_currency_market(path, request, fx_specs)
    sensitivity_market = build_ore_sensitivity_market(
        simulation_market_file, base_market.market,
        curve_coupon_mode=curves_at_par,
        required_index_names=_selected_projection_dependencies(request, selected_trades))
    fx_bindings = dict(base_market.fx_bindings)
    if len(base_market.curve_evidences) != 1:
        raise UnsupportedSensitivityError("single-pair risk diagnostic requires exactly one cross-currency curve")
    curve_evidence, = base_market.curve_evidences
    market_provenance = base_market.market.provenance
    source_hashes = tuple(sorted(base_market.risk_snapshot.source_sha256.items()))

    shift_tenors: dict[str, tuple[str, ...]] = {}
    base_values: dict[RiskFactorKey, float] = {}
    for shift in specs:
        if shift.key.kind == "DISCOUNT_CURVE":
            currency = shift.currency
            tenor = shift.key.coordinate_value("pillar")
            if currency is None or shift.source_role != "DiscountingCurves" or tenor is None:
                raise UnsupportedSensitivityError("selected discount node lacks explicit currency, role, or tenor")
            provenance = market_provenance.get(f"discount:{currency}")
            curve_id = provenance.get("curve_id") if isinstance(provenance, Mapping) else None
            expected_node = f"discount-curve/{curve_id}/{currency}/{tenor}"
            if not curve_id or not isinstance(shift.source_key, BuiltNodeKey) or shift.source_key.value != expected_node:
                raise UnsupportedSensitivityError("selected discount node differs from its configured pricing curve")
            tenors = tuple(item.key.coordinate_value("pillar") for item in specs
                           if item.key.kind == "DISCOUNT_CURVE" and item.currency == currency)
            if not tenors or any(item is None for item in tenors):
                raise UnsupportedSensitivityError("selected discount curve has incomplete configured shift tenors")
            shift_tenors[currency] = tuple(str(item) for item in tenors)
            base_values[shift.key] = ore_discount_zero_rate(
                sensitivity_market, currency, tenor)
        else:
            binding = fx_bindings.get(shift.key)
            if binding is None or shift.fx_spot_binding != binding:
                raise UnsupportedSensitivityError("selected FX node differs from its source quote binding")
            source_spot = sensitivity_market.market.fx_spots_asof.get(binding.source_pair)
            if source_spot is None:
                raise UnsupportedSensitivityError("selected FX node has no sensitivity-market spot quote")
            base_values[shift.key] = binding.node_value_from_source(float(source_spot))

    if len(shift_tenors) != len({shift.currency for shift in specs
                                if shift.key.kind == "DISCOUNT_CURVE"}):
        raise UnsupportedSensitivityError("selected discount nodes have conflicting currency metadata")
    for currency, tenors in shift_tenors.items():
        grid = sensitivity_market.curve_grids.get(currency)
        if grid is None or any(tenor not in grid.tenors for tenor in tenors):
            raise UnsupportedSensitivityError(
                f"selected ORE discount nodes do not resolve to the {currency} simulation grid")

    cashflow_specs = compile_cashflow_specs(
        request, index_overrides=base_market.market.index_overrides)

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
    simulation_fingerprint = _simulation_market_fingerprint(
        simulation_market_file, sensitivity_market)
    base_fingerprint = _node_state_fingerprint(
        base_values, context=(source_hashes, curve_evidence.curve_id, simulation_fingerprint))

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
            if shift.key.kind == "DISCOUNT_CURVE":
                bump_size = abs(difference) / old if shift.kind == "relative" else abs(difference)
                scenario = bump_ore_discount_curve(scenario, OREDiscountCurveBump(
                    shift.currency or "", shift.key.coordinate_value("pillar") or "",
                    shift_tenors[shift.currency or ""], bump_size,
                    shift.kind, direction))
            else:
                bump_size = abs(difference) / old if shift.kind == "relative" else abs(difference)
                scenario = bump_ore_fx_spot(scenario, OREFxSpotBump(
                    fx_bindings[shift.key], bump_size, shift.kind, direction))
        fingerprint = _bumped_node_state_fingerprint(
            factor_values, base_values=base_values, base_fingerprint=base_fingerprint)
        return ScenarioValuation(value_market(scenario.market), fingerprint, rebuilt=1)

    scenario_result = reprice_factor_sensitivities(
        shifts=specs, base_values=base_values, compute_gamma=compute_gamma,
        evaluate=evaluate, cross_pairs=cross_pairs,
    )
    return MarketRiskNodeRepricing(
        RawPricingSensitivity(request.context.asof, request.context.base_currency,
                              selected_trades, scenario_result),
        curve_evidence, MappingProxyType(fx_bindings), sensitivity_market,
    )


__all__ = ["MarketRiskNodeRepricing", "MarketRiskRawRepricing",
           "reprice_market_risk_cross_currency_scope", "reprice_market_risk_simulation_nodes"]
