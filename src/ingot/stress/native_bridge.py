"""Authenticate the stress domain against the existing exact native P repricer."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from ingot.domain.analytics_request import Portfolio, ValuationSettings
from ingot.domain.context import ValuationContext
from ingot.market.fx_spot import FxSpotQuote
from ingot.market.native_inputs import MarketConfiguration, MarketInputs
from ingot.market.optionlet_vol_quote import FlatOptionletVolQuote
from ingot.market_risk.batched_exact import BatchedExactPlan, prepare_batched_exact
from ingot.risk_factors import RiskFactorKey

from .domain import StressDomain
from .limits import StressFactorMetadata
from .market import StressMarket, _market_from_exact_plan
from .search import (
    StressCandidate, StressObjective, StressResult, _search_candidates,
)


@dataclass(frozen=True, slots=True)
class BatchedStressMarket:
    """One exact source-selected stress market plus its existing pricing plan."""
    market: StressMarket
    plan: BatchedExactPlan

    def __post_init__(self):
        if (type(self.market) is not StressMarket or type(self.plan) is not BatchedExactPlan
                or self.market.pricing_plan_identity != self.plan.identity
                or self.market.risk_axis != self.plan.risk_axis
                or self.market.trade_ids != self.plan.trade_ids
                or self.market.reporting_currency != self.plan.reporting_currency
                or tuple(float(level).hex() for level in self.market.base_values.values()) !=
                   tuple(float(level).hex() for level in self.plan.base_values)):
            raise ValueError("stress market and exact native pricing plan are not the same source")


def prepare_batched_stress_market(
    *, portfolio: Portfolio, context: ValuationContext, market_inputs: MarketInputs,
    market_configuration: MarketConfiguration, spots: Sequence[FxSpotQuote] = (),
    settings: ValuationSettings = ValuationSettings(),
    optionlet_vols: Mapping[str, FlatOptionletVolQuote] | None = None,
    metadata: Mapping[RiskFactorKey, StressFactorMetadata] | None = None,
    provenance: str = "native-batched-exact-stress",
) -> BatchedStressMarket:
    """Compile the actual source portfolio through INGOT's exact repricer.

    The returned axis supports the existing exact built-node IRS/FX/flat
    normal optionlet plan only. Credit/equity factor domains can instead
    use explicit registered sources and their own exact repricing callback.
    """
    plan = prepare_batched_exact(
        portfolio=portfolio, context=context, market=market_inputs,
        market_configuration=market_configuration, spots=spots,
        settings=settings, optionlet_vols=optionlet_vols,
    )
    return BatchedStressMarket(
        market=_market_from_exact_plan(portfolio, plan, metadata=metadata, provenance=provenance),
        plan=plan,
    )


def search_batched_stress_candidates(
    domain: StressDomain, *, prepared: BatchedStressMarket,
    candidates: Sequence[StressCandidate],
    objective: StressObjective = StressObjective(), max_candidates: int = 10_000,
) -> StressResult:
    """Authenticate axis/base/source and verify every supplied candidate exactly."""
    if type(domain) is not StressDomain or type(prepared) is not BatchedStressMarket:
        raise TypeError("typed stress domain and prepared exact market required")
    if domain.market.identity != prepared.market.identity:
        raise ValueError("stress domain does not bind this exact prepared valuation source")
    return _search_candidates(
        domain, candidates=candidates, objective=objective,
        evaluate=prepared.plan.evaluate_absolute,
        max_candidates=max_candidates, evaluation_mode="native_compiled_exact_plan",
    )


__all__ = ["BatchedStressMarket", "prepare_batched_stress_market",
           "search_batched_stress_candidates"]
