"""Ordinary valuation on the pricing market selected by MarketRisk XML."""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from ingot.adapters.risk_inputs.market_risk_rates_fx_scope import (
    MarketRiskRatesFxScope, build_market_risk_rates_fx_scope,
)
from ingot.adapters.risk_inputs.market_risk_source_identity import market_risk_source_sha256
from ingot.adapters.risk_inputs.market_risk_ordinary_ois import price_plain_ordinary_ois
from ingot.adapters.risk_inputs.ore_cross_currency_market import (
    build_market_risk_cross_currency_market,
)
from ingot.domain import EvaluatedFXForward, FXForward, PricingResult, Swap
from ingot.errors import UnsupportedInputError
from ingot.market.contracts import compile_cashflow_specs
from ingot.market.evaluation import evaluate_cashflows
from ingot.market_types import BuiltMarket
from ingot.pricing import price
from ingot.conventions.indices import resolve_index


@dataclass(frozen=True, slots=True)
class MarketRiskOrdinaryPricing:
    """Ordinary NPV/cashflow valuation and its selected source-market receipt.

    This contains only the rates/FX trades admitted by the source-selected
    MarketRisk scope. It is not a completion claim for the whole portfolio.
    """

    scope: MarketRiskRatesFxScope
    result: PricingResult
    evaluated_fx_forwards: tuple[EvaluatedFXForward, ...]
    pricing_market: BuiltMarket
    market_provenance: Mapping[str, Mapping[str, object]]
    source_sha256: Mapping[str, str]

    def __post_init__(self) -> None:
        if (not isinstance(self.scope, MarketRiskRatesFxScope)
                or not isinstance(self.result, PricingResult)
                or not isinstance(self.pricing_market, BuiltMarket)):
            raise TypeError("MarketRisk scope and ordinary PricingResult are required")
        evaluated_fx = tuple(self.evaluated_fx_forwards)
        fx_trade_ids = {trade.trade_id for trade in self.result.trades
                        if isinstance(trade, FXForward)}
        if (any(not isinstance(row, EvaluatedFXForward) for row in evaluated_fx)
                or len({row.trade_id for row in evaluated_fx}) != len(evaluated_fx)
                or {row.trade_id for row in evaluated_fx} != fx_trade_ids):
            raise ValueError("MarketRisk ordinary pricing must retain each selected FX forward valuation")
        provenance = {key: MappingProxyType(dict(value))
                      for key, value in self.market_provenance.items()}
        hashes = dict(self.source_sha256)
        if (not provenance or not hashes or any(len(value) != 64 for value in hashes.values())
                or {trade.trade_id for trade in self.result.trades}
                != set(self.scope.selected_trade_ids)):
            raise ValueError("ordinary MarketRisk valuation lacks selected source evidence")
        if any(value.get("market_role") != "pricing" for value in provenance.values()):
            raise ValueError("ordinary MarketRisk valuation must use the selected pricing role")
        object.__setattr__(self, "market_provenance", MappingProxyType(provenance))
        object.__setattr__(self, "source_sha256", MappingProxyType(hashes))
        object.__setattr__(self, "evaluated_fx_forwards", evaluated_fx)


def price_market_risk_ordinary_scope(
    ore_xml: str | Path, *, scope: MarketRiskRatesFxScope | None = None,
) -> MarketRiskOrdinaryPricing:
    """Price source-selected plain swaps and FX forwards on the pricing role.

    The FX Forward and cross-currency basis helper segments are built by the
    same selected-market curve factory already used by MarketRisk. Trade
    values then go through INGOT's ordinary cashflow and pricing kernels;
    sensitivity base marks are never used as NPV inputs.
    """
    entrypoint = Path(ore_xml).resolve()
    scope = (build_market_risk_rates_fx_scope(entrypoint, include_swap_extensions=True,
                                              include_ordinary_ois=True)
             if scope is None else scope)
    if (not isinstance(scope, MarketRiskRatesFxScope)
            or scope.entrypoint != entrypoint):
        raise TypeError("ordinary MarketRisk pricing requires its matching source scope")
    if not scope.selected_trade_ids:
        raise UnsupportedInputError("ordinary MarketRisk pricing has no supported selected trades")
    source_hashes = dict(market_risk_source_sha256(scope))
    market = build_market_risk_cross_currency_market(
        entrypoint, scope.request, scope.sensitivity.shifts, market_role="pricing")
    if any(source_hashes.get(key) != value
           for key, value in market.risk_snapshot.source_sha256.items()):
        raise UnsupportedInputError("ordinary MarketRisk market differs from the selected source receipt")
    ois_trades = tuple(
        trade for trade in scope.request.portfolio
        if isinstance(trade, Swap) and len(trade.legs) == 2
        and all(leg.leg_type == "float" for leg in trade.legs)
        and sum(resolve_index(leg.index).overnight for leg in trade.legs if leg.index) == 1
    )
    ois_ids = {trade.trade_id for trade in ois_trades}
    ordinary_request = replace(
        scope.request,
        portfolio=tuple(trade for trade in scope.request.portfolio if trade.trade_id not in ois_ids),
    )
    cashflow_specs = compile_cashflow_specs(
        ordinary_request, index_overrides=market.market.index_overrides)
    cashflows = evaluate_cashflows(ordinary_request, cashflow_specs, market.market)
    result = price(scope.request.context, ordinary_request.portfolio, cashflows, market.market)
    if ois_trades:
        ois_flows, ois_valuations, ois_npvs = price_plain_ordinary_ois(
            entrypoint, scope.request.input_dir, market.market, ois_trades)
        npvs = dict(result.npvs)
        npvs.update(ois_npvs)
        result = PricingResult(
            result.context, scope.request.portfolio,
            (*result.cashflows, *ois_flows), npvs,
            (*result.valuations, *ois_valuations), result.capfloor_valuations,
            result.fx_swap_legs, result.fx_swap_cashflows,
        )
    if dict(market_risk_source_sha256(scope)) != source_hashes:
        raise UnsupportedInputError("MarketRisk source changed during ordinary pricing")
    module_digest = sha256(Path(__file__).read_bytes()).hexdigest()
    provenance = {
        key: {**dict(value),
              "requested_market_configuration": scope.request.market_configuration,
              "ordinary_pricing_adapter_sha256": module_digest}
        for key, value in market.market.provenance.items()
    }
    evaluated_fx_forwards = tuple(flow for flow in cashflows
                                  if isinstance(flow, EvaluatedFXForward))
    return MarketRiskOrdinaryPricing(scope, result, evaluated_fx_forwards, market.market,
                                     provenance, source_hashes)


__all__ = ["MarketRiskOrdinaryPricing", "price_market_risk_ordinary_scope"]
