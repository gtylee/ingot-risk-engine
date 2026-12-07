"""Source-bound raw repricing for the selected FX-forward MarketRisk slice."""
from __future__ import annotations

from dataclasses import dataclass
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
    ORESensitivityMarket, build_ore_sensitivity_market,
)
from ingot.domain import RunRequest
from ingot.market import compile_cashflow_specs, evaluate_cashflows
from ingot.pricing import price
from ingot.risk_factors import RiskFactorKey, RiskFactorRegistry
from ingot.sensitivity.coupon_mode import coupon_mode
from ingot.sensitivity.fx_spot import FxSpotNodeBinding
from ingot.sensitivity.repricing import ScenarioValuation, reprice_quote_sensitivities
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError
from ingot.market_graph.cache import stable_digest


@dataclass(frozen=True, slots=True)
class MarketRiskRawRepricing:
    pricing: RawPricingSensitivity
    curve_evidence: CrossCurrencyMarketEvidence
    fx_bindings: Mapping[RiskFactorKey, FxSpotNodeBinding]
    sensitivity_market: ORESensitivityMarket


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
        simulation_market_file, base_market.market)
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
    curve_evidence = base_market.evidence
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
    scenario_result = reprice_quote_sensitivities(
        shifts=specs, base_quotes=base_quotes, compute_gamma=compute_gamma,
        evaluate=evaluate, cross_pairs=(),
    )
    return MarketRiskRawRepricing(
        RawPricingSensitivity(request.context.asof, request.context.base_currency,
                              selected_trades, scenario_result),
        curve_evidence, MappingProxyType(dict(fx_bindings)), sensitivity_market,
    )


__all__ = ["MarketRiskRawRepricing", "reprice_market_risk_cross_currency_scope"]
