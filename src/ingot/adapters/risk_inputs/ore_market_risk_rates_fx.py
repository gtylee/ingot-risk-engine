"""Original aligned rates/FX par sensitivity and per-trade raw repricing."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from ingot.adapters.ore_market_selection import resolve_pricing_configuration
from ingot.adapters.risk_inputs.market_risk_source_identity import market_risk_source_sha256
from ingot.adapters.risk_inputs.market_risk_rates_fx_scope import (
    MarketRiskRatesFxScope, build_market_risk_rates_fx_scope,
)
from ingot.adapters.risk_inputs.ore_cross_currency_market import build_market_risk_cross_currency_market
from ingot.adapters.risk_inputs.ore_index_sensitivity_market import (
    OREIndexCurveBump, bump_ore_index_curve, ore_index_zero_rate,
)
from ingot.adapters.risk_inputs.ore_market import _coupon_policy, _verify_layout
from ingot.adapters.risk_inputs.ore_market_risk_pricing import _simulation_market_fingerprint
from ingot.adapters.risk_inputs.ore_par_instruments import resolve_par_instruments, par_quotes_and_pillars
from ingot.adapters.risk_inputs.ore_sensitivity_market import (
    OREDiscountCurveBump, OREFxSpotBump, ORESensitivityMarket, build_ore_sensitivity_market,
    bump_ore_discount_curve, bump_ore_fx_spot, ore_discount_zero_rate,
)
from ingot.market.fx import fx_spot_conversion_factor
from ingot.market_graph.cache import stable_digest
from ingot.risk_factors import BuiltNodeKey, RiskFactorKey
from ingot.sensitivity.coupon_mode import coupon_mode
from ingot.sensitivity.par_conversion import ParJacobian, convert_zero_to_par, extract_par_jacobian
from ingot.sensitivity.repricing import RepricingResult, ScenarioValuation, reprice_factor_sensitivities
from ingot.adapters.risk_inputs.rates_fx_trade_valuation import prepare_risk_trade, value_prepared_risk_trade
from ingot.sensitivity.types import UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class MarketRiskRatesFxTrade:
    trade_id: str
    trade_currency: str
    base_to_trade: float
    repricing: RepricingResult
    par_delta_pnl: Mapping[RiskFactorKey, float]


@dataclass(frozen=True, slots=True)
class MarketRiskRatesFxValuation:
    scope: MarketRiskRatesFxScope
    market: ORESensitivityMarket
    base_nodes: Mapping[RiskFactorKey, float]
    par_rates: Mapping[RiskFactorKey, float]
    jacobian: ParJacobian | None
    trades: tuple[MarketRiskRatesFxTrade, ...]
    source_sha256: Mapping[str, str]


def reprice_market_risk_rates_fx_scope(
    ore_xml: Path, *, trade_ids: tuple[str, ...] | None = None,
    additional_index_names: tuple[str, ...] = (), include_swap_extensions: bool = False,
    capfloor_only: bool = False,
) -> MarketRiskRatesFxValuation:
    scope = build_market_risk_rates_fx_scope(ore_xml, trade_ids=trade_ids,
                                          additional_index_names=additional_index_names,
                                          include_swap_extensions=include_swap_extensions,
                                          capfloor_only=capfloor_only)
    request = scope.request
    source_sha256 = market_risk_source_sha256(scope)
    specs = scope.sensitivity.shifts
    rates = tuple(shift for shift in specs if shift.key.kind != "FX_SPOT")
    if any(shift.kind != "absolute" or shift.scheme != "forward" for shift in rates):
        raise UnsupportedSensitivityError("expanded par risk requires absolute forward rate shifts")
    for shift in specs:
        _verify_layout(shift, scope.registry, "market-risk-configured-nodes-v1")
    selected = resolve_pricing_configuration(request.market_config_file, request.market_configuration)
    if any(name.startswith("__XCCY__-") for name in selected.objects["YieldCurves"].values.keys()):
        raise UnsupportedSensitivityError("explicit cross-currency yield roles are outside this discount fallback scope")
    curve_mode = _coupon_policy(scope.entrypoint, "useAtParCouponsCurves")
    trade_mode = _coupon_policy(scope.entrypoint, "useAtParCouponsTrades")
    with coupon_mode(curve_mode):
        initial = build_market_risk_cross_currency_market(scope.entrypoint, request, specs)
        if any(source_sha256.get(key) != value for key, value in initial.risk_snapshot.source_sha256.items()):
            raise UnsupportedSensitivityError("resolved MarketRisk source identity differs from rebuilt raw market")
        source_market = initial.market
        instruments = (resolve_par_instruments(
            scope.sensitivity_file, request.conventions_file, rates, source_market.index_overrides,
            base_currency=request.context.base_currency)
            if scope.par_sensitivity or (scope.align_pillars and scope.capfloor_only) else ())
        dates_discount, dates_index = {}, {}
        if scope.align_pillars:
            _, pillars = par_quotes_and_pillars(instruments, source_market, at_par=trade_mode, value=False)
            for instrument in instruments:
                destination = dates_discount if instrument.key.kind == "DISCOUNT_CURVE" else dates_index
                destination.setdefault(instrument.key.qualifier, {})[instrument.tenor] = pillars[instrument.key]
        sim = build_ore_sensitivity_market(
            scope.simulation_file, source_market, curve_coupon_mode=curve_mode,
            required_index_names=tuple(initial.risk_snapshot.index_forward_curves),
            aligned_discount_dates=dates_discount, aligned_index_dates=dates_index)
    base_nodes, tenors = {}, {}
    for shift in specs:
        key = shift.key
        if key.kind == "FX_SPOT":
            binding = initial.fx_bindings[key]
            base_nodes[key] = binding.node_value_from_source(sim.market.fx_spots_asof[binding.source_pair])
            continue
        discount = key.kind == "DISCOUNT_CURVE"
        label = "pillar" if discount else "tenor"
        tenor = key.coordinate_value(label)
        name = key.qualifier
        mapping = initial.risk_snapshot.currency_discount_curves if discount else initial.risk_snapshot.index_forward_curves
        curve_id = mapping.get(name)
        expected = f"{'discount' if discount else 'index'}-curve/{curve_id}/{name}/{tenor}"
        if not curve_id or not isinstance(shift.source_key, BuiltNodeKey) or shift.source_key.value != expected:
            raise UnsupportedSensitivityError("expanded raw node binding differs from the source curve")
        base_nodes[key] = (ore_discount_zero_rate if discount else ore_index_zero_rate)(sim, name, tenor)
        tenors.setdefault((key.kind, name), []).append(tenor)
    base_identity = stable_digest((tuple(sorted(initial.risk_snapshot.source_sha256.items())),
                                  _simulation_market_fingerprint(scope.simulation_file, sim)))

    def state(nodes: Mapping[RiskFactorKey, float]) -> ORESensitivityMarket:
        result = sim
        for shift in specs:
            key = shift.key
            before, after = base_nodes[key], nodes.get(key, base_nodes[key])
            difference = after - before
            if difference == 0:
                continue
            direction = "up" if difference > 0 else "down"
            size = abs(difference) if shift.kind == "absolute" else abs(difference) / abs(before)
            if key.kind == "DISCOUNT_CURVE":
                result = bump_ore_discount_curve(result, OREDiscountCurveBump(
                    key.qualifier, key.coordinate_value("pillar"), tuple(tenors[(key.kind, key.qualifier)]),
                    size, shift.kind, direction))
            elif key.kind == "INDEX_CURVE":
                result = bump_ore_index_curve(result, OREIndexCurveBump(
                    key.qualifier, key.coordinate_value("tenor"), tuple(tenors[(key.kind, key.qualifier)]),
                    size, shift.kind, direction))
            else:
                result = bump_ore_fx_spot(result, OREFxSpotBump(initial.fx_bindings[key], size, shift.kind, direction))
        return result

    prepared = tuple(prepare_risk_trade(
        trade, overrides=source_market.index_overrides, at_par=trade_mode,
        fx_settlements=request.fx_settlement_dates) for trade in request.portfolio)
    ordered = tuple(base_nodes)
    cache: dict[tuple[float, ...], tuple[dict[str, float], str]] = {}

    def valuation(nodes: Mapping[RiskFactorKey, float], trade_id: str) -> ScenarioValuation:
        coordinate = tuple(nodes[key] for key in ordered)
        cached = cache.get(coordinate)
        rebuilt = 0
        if cached is None:
            market = state(nodes).market
            values = {trade.trade_id: value_prepared_risk_trade(trade, market) for trade in prepared}
            cached = (values, stable_digest((base_identity, coordinate)))
            cache[coordinate] = cached
            rebuilt = 1
        return ScenarioValuation(cached[0][trade_id], cached[1], rebuilt=rebuilt, reused=1-rebuilt)

    def par_quotes(nodes: Mapping[RiskFactorKey, float]):
        return par_quotes_and_pillars(instruments, state(nodes).market, at_par=trade_mode)[0]

    raw_nodes = {shift.key: base_nodes[shift.key] for shift in rates}
    raw_shifts = {shift.key: shift.size for shift in rates}
    if scope.par_sensitivity:
        par_rates = par_quotes(raw_nodes)
        jacobian = extract_par_jacobian(
            raw_nodes, tuple(raw_nodes), raw_shifts, par_quotes, scope.registry,
            selected_market=selected, difference_scheme="forward")
    else:
        par_rates = {}
        jacobian = None
    results = []
    for trade in prepared:
        raw = reprice_factor_sensitivities(
            shifts=specs, base_values=base_nodes, compute_gamma=scope.sensitivity.compute_gamma,
            evaluate=lambda nodes: valuation(nodes, trade.trade_id),
            cross_pairs=scope.sensitivity.cross_pairs)
        by_key = {factor.shift.key: factor for factor in raw.factors}
        # ORE par conversion changes only the raw rate-node vector. FX spot
        # factors pass through the par sensitivity stream unchanged.
        converted = convert_zero_to_par(
            jacobian, scope.registry, {key: by_key[key].delta_pnl for key in raw_nodes},
            raw_shifts, raw_shifts, selected_market=selected)
        converted.update({key: factor.delta_pnl for key, factor in by_key.items() if key.kind == "FX_SPOT"})
        conversion = fx_spot_conversion_factor(sim.market.fx_spots_asof,
                                                request.context.base_currency, trade.currency)
        results.append(MarketRiskRatesFxTrade(trade.trade_id, trade.currency, conversion,
                                               raw, MappingProxyType(converted)))
    if dict(source_sha256) != dict(market_risk_source_sha256(scope)):
        raise UnsupportedSensitivityError("MarketRisk source identity changed during rate repricing")
    return MarketRiskRatesFxValuation(
        scope, sim, MappingProxyType(base_nodes), MappingProxyType(par_rates), jacobian, tuple(results), source_sha256)
