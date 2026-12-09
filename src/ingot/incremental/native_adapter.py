"""Compose the independently validated exact incremental native stages.

The adapter is stateless; only the containing transaction's bounded immutable
artifacts survive. Never cache a mutable market or add/subtract old net cubes.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping

from ingot.api import _market_result
from ingot.domain.analytics_request import AnalyticsRequest
from ingot.domain.analytics_results import (
    AnalyticsResult, NativePricingResult, NativeTradeValuation,
)
from ingot.domain.trades import Swap
from ingot.errors import UnsupportedAnalyticsError
from ingot.market.native_recipes import resolve_native_curves_incremental
from ingot.market.native_recipe_types import NativeCurveRecipe
from ingot.market_graph.cache import MarketBuildCache, MarketCacheSnapshot
from ingot.native_cross_currency import CrossCurrencyLgmRequest
from ingot.products.bond_terms import BondContract

from .audit import StageCount, StageExecution, source_identity
from .credit import (
    CreditOnlyXvaGeneration, assert_credit_only_source,
    prepare_credit_only_xva, rerun_credit_only_xva,
)
from .deterministic import update_deterministic_pricing
from .deterministic_types import DeterministicPricingState
from .session import IncrementalFallback
from .types import IncrementalSnapshot, SemanticDiff

_MARKET = "native_market_cache"
_DETERMINISTIC = "native_deterministic_state"
_CREDIT = "native_credit_generation"


def _require_deterministic_scope(request: AnalyticsRequest):
    if request.analytics.advanced or not request.analytics.pricing:
        raise IncrementalFallback("selected deterministic analytics do not cover scenario/risk/calibration or non-pricing requests")
    for trade in request.portfolio.trades:
        if type(trade) not in (Swap, BondContract):
            raise IncrementalFallback("trade family outside exact incremental deterministic scope")
        if isinstance(trade, BondContract) and (
                request.market.index_conventions or trade.credit_curve_id is not None
                or any(request.market.index_conventions.resolve(index).overnight
                       for index in trade.floating_indices)):
            raise IncrementalFallback("bond convention/credit scope requires complete native pricing")


def _pricing_result(request, state):
    values = tuple(state.entries[key].value for key in state.ordered_trade_ids)
    trades = tuple(NativeTradeValuation(
        trade_id=value.trade_id, currency=value.currency,
        npv=value.npv, product_type=value.product_type) for value in values)
    bonds = state.bond_values
    if not request.analytics.cashflows:
        bonds = tuple(replace(bond, cashflows=()) for bond in bonds)
    return NativePricingResult(
        context=request.context, trades=trades,
        cashflows=state.cashflows if request.analytics.cashflows else (), bonds=bonds)


def _curve_counts(request, market):
    recipes = {curve.curve_id for curve in request.market.curves
               if isinstance(curve, NativeCurveRecipe)}
    records = tuple(row for row in market.build.records if row.node_key in recipes)
    return (
        StageCount("physical_curves", market.build.rebuilt_count,
                   market.build.reused_count, "curve"),
        StageCount("helper_geometry_receipts", len(records), 0, "quote recipe"),
        StageCount("curve_bootstraps", sum(not row.reused for row in records),
                   sum(row.reused for row in records), "quote recipe"),
    )


def _trade_counts(state):
    total = len(state.ordered_trade_ids)
    repriced = len(state.repriced_trade_ids)
    return (
        StageCount("trade_dependency_geometry", len(state.geometry_compiled_trade_ids),
                   len(state.geometry_reused_trade_ids), "trade geometry"),
        StageCount("local_trade_pricing", repriced, total - repriced, "trade"),
        StageCount("reporting_conversion", len(state.reporting_recomputed_trade_ids),
                   len(state.reused_trade_ids), "trade"),
    )


@dataclass(frozen=True, slots=True)
class NativeIncrementalAdapter:
    """Use exact staged deterministic pricing and static credit-only XVA.

    - Ordinary typed pricing: physical curve DAG and local trade geometry/PV.
    - Native cross-currency LGM: supported same-event-grid term/FX edits
      reuse identical paths and unchanged trade marks, including supported
      historical fixing corrections on explicit dated curves, then reaggregate only
      affected legal nets and reintegrate affected static credit. Credit-only
      changes retain exposure; incompatible grids or other source changes
      run the complete model again. Other exact native lanes retain the
      phase-one static-credit-only optimization where supported.
    - Other supported cold lanes: complete run with explicit fallback; no
      stale cache, incremental model, AAD, issuer risk or collateral claim.

    Market cache retention is additionally bounded by the parent session's
    complete artifact budget. Small cache limits affect hits, not prices.
    """
    market_cache_max_entries: int = 512
    market_cache_max_bytes: int = 8 * 1024**2
    same_grid_trade_updates: bool = True
    same_grid_max_cube_bytes: int = 512 * 1024**2

    def __post_init__(self):
        if (type(self.market_cache_max_entries) is not int or self.market_cache_max_entries < 1
                or type(self.market_cache_max_bytes) is not int or self.market_cache_max_bytes < 1):
            raise ValueError("native incremental market cache entry and byte budgets must be positive")
        if type(self.same_grid_trade_updates) is not bool:
            raise ValueError("same_grid_trade_updates must be bool")
        if type(self.same_grid_max_cube_bytes) is not int or self.same_grid_max_cube_bytes < 1:
            raise ValueError("same-grid logical raw mark and workspace byte budget must be positive")

    def prepare(self, snapshot: IncrementalSnapshot,
                previous: IncrementalSnapshot | None,
                previous_artifacts: Mapping[str, object],
                changes: SemanticDiff) -> StageExecution:
        if (changes.after_digest != snapshot.source_digest or changes.before_digest !=
                (previous.source_digest if previous is not None else None)):
            raise ValueError("native incremental stage differs from proposed/parent source")
        if isinstance(snapshot.request, AnalyticsRequest):
            return self._deterministic(snapshot, previous_artifacts)
        if isinstance(snapshot.request, CrossCurrencyLgmRequest):
            if self.same_grid_trade_updates:
                from .native_xva_adapter import execute_same_grid_xva
                return execute_same_grid_xva(
                    snapshot, previous, previous_artifacts, changes,
                    max_cube_bytes=self.same_grid_max_cube_bytes,
                    credit_only_fallback=self._cross_currency_credit_only)
            return self._cross_currency_credit_only(snapshot, previous, previous_artifacts, changes)
        raise IncrementalFallback("request family outside native incremental scope")

    def _deterministic(self, snapshot, artifacts):
        request = snapshot.request
        _require_deterministic_scope(request)
        previous_market = artifacts.get(_MARKET)
        previous_pricing = artifacts.get(_DETERMINISTIC)
        if previous_market is not None and not isinstance(previous_market, MarketCacheSnapshot):
            raise TypeError("retained native market artifact is invalid")
        if previous_pricing is not None and not isinstance(previous_pricing, DeterministicPricingState):
            raise TypeError("retained native deterministic artifact is invalid")
        cache = (MarketBuildCache.from_snapshot(previous_market) if previous_market is not None
                 else MarketBuildCache(max_entries=self.market_cache_max_entries,
                                       max_bytes=self.market_cache_max_bytes))
        market = resolve_native_curves_incremental(
            request.market, cache=cache, market_configuration=request.market_configuration)
        counts = _curve_counts(request, market)
        try:
            pricing = update_deterministic_pricing(
                request, market.built_curves, previous=previous_pricing)
        except UnsupportedAnalyticsError as exc:
            # Stages completed before discovering an unsupported dependency
            # are kept out of the published cache and disclosed in the receipt.
            raise IncrementalFallback(
                "deterministic geometry outside incremental scope: " + str(exc),
                discarded_stages=counts) from exc
        curves = {key: curve.resolve(request.context.asof)
                  for key, curve in market.built_curves.items()}
        result = AnalyticsResult(_pricing_result(request, pricing),
            _market_result(request, curves, market.built_curves, market.calibrations))
        return StageExecution(snapshot.source_digest, result, counts + _trade_counts(pricing),
            {_MARKET: market.cache_snapshot, _DETERMINISTIC: pricing})

    def _cross_currency_credit_only(self, snapshot, previous, artifacts, changes):
        request = snapshot.request
        retained = artifacts.get(_CREDIT)
        if retained is not None:
            if not isinstance(retained, CreditOnlyXvaGeneration):
                raise TypeError("retained credit artifact is invalid")
            if previous is None or source_identity(retained.request) != previous.source_digest:
                raise ValueError("retained credit generation differs from committed parent source")
        reason = None
        if retained is not None and changes.sections == ("credit",):
            assert_credit_only_source(retained, request)
            previous_own = {row.netting_set: row.own_curve.obligor
                            for row in retained.request.credit.netting_sets}
            # The standalone static-credit optimizer explicitly excludes
            # own-obligor changes; the complete native source may still run.
            if all(previous_own.get(row.netting_set) == row.own_curve.obligor
                   for row in request.credit.netting_sets):
                generation = rerun_credit_only_xva(retained, credit=request.credit)
                if source_identity(generation.request) == snapshot.source_digest:
                    counts = (
                        StageCount("path_generation", 0, 1, "simulation"),
                        StageCount("path_marks", 0, len(request.portfolio.trades), "trade"),
                        StageCount("exposure_profiles", 0, 1, "aggregation"),
                        StageCount("credit_integration", len(generation.receipt.changed_netting_sets),
                                   len(generation.receipt.reused_netting_sets), "netting set"),
                    )
                    return StageExecution(snapshot.source_digest,
                        (generation.paths, generation.exposure, generation.xva),
                        counts, {_CREDIT: generation})
                reason = "credit equality did not preserve exact source receipt"
            else:
                reason = "own obligor or net membership changed; complete valuation required"
        elif previous is not None:
            reason = ("noncredit source changed; complete path valuation required" if retained is not None
                      else "compatible credit generation not retained")
        generation = prepare_credit_only_xva(request)
        counts = (
            StageCount("path_generation", 1, 0, "simulation"),
            StageCount("path_marks", len(request.portfolio.trades), 0, "trade"),
            StageCount("exposure_profiles", 1, 0, "aggregation"),
            StageCount("credit_integration", len(generation.receipt.changed_netting_sets), 0, "netting set"),
        )
        return StageExecution(snapshot.source_digest,
            (generation.paths, generation.exposure, generation.xva),
            counts, {_CREDIT: generation}, fallback_reason=reason)


__all__ = ["NativeIncrementalAdapter"]
