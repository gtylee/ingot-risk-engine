"""Transactional session around existing typed native computation entry points.

One committed source and bounded reusable artifacts, with an explicit
fallback rather than assuming a source edit is locally repriceable.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from threading import RLock
from time import perf_counter
from types import MappingProxyType
from typing import Mapping, Protocol

from ingot.api import run
from ingot.domain.analytics_request import AnalyticsRequest, Portfolio
from ingot.domain.analytics_results import AnalyticsResult
from ingot.domain.native_analytics import NativeExposureResult, NativeXvaResult
from ingot.market.native_inputs import DatedCurve
from ingot.market.native_recipe_types import NativeCurveRecipe
from ingot.native_cross_currency import CrossCurrencyLgmRequest, run_cross_currency_lgm
from ingot.simulation.paths import ScenarioPaths

from .audit import ExecutionReceipt, StageCount, StageExecution, immutable_storage_bytes
from .types import (
    ChangeSet, CreditChange, CurveChange, DiscountNodeChange, FixingChange,
    IncrementalSnapshot, IncrementalRequest, QuoteChange, RequestReplacement,
    SemanticDiff, SpotChange, TradeChange,
)


class StaleGenerationError(ValueError):
    """The caller attempted to change a generation that is no longer current."""


class IncrementalFallback(Exception):
    """A trusted adapter cannot reuse this source; cold valuation is required.

    Report any actual completed work subsequently discarded by the fallback.
    """
    def __init__(self, reason: str, *, discarded_stages: tuple[StageCount, ...] = ()):
        if type(reason) is not str or not reason.strip():
            raise ValueError("fallback must identify the unsupported dependency")
        discarded = tuple(discarded_stages)
        if any(type(row) is not StageCount for row in discarded):
            raise TypeError("discarded work counts must be typed")
        super().__init__(reason.strip())
        self.discarded_stages = discarded


class StageAdapter(Protocol):
    """Stage composition seam; never mutate published artifacts in place."""
    def prepare(self, snapshot: IncrementalSnapshot,
                previous: IncrementalSnapshot | None,
                previous_artifacts: Mapping[str, object],
                changes: SemanticDiff) -> StageExecution: ...


@dataclass(frozen=True, slots=True)
class IncrementalOutcome:
    snapshot: IncrementalSnapshot
    result: object
    changes: SemanticDiff
    receipt: ExecutionReceipt


@dataclass(frozen=True, slots=True)
class _Committed:
    snapshot: IncrementalSnapshot
    result: object | None
    artifacts: Mapping[str, object]
    receipt: ExecutionReceipt


def _upsert(items, key, value, label):
    if value is None:
        if key not in items:
            raise ValueError(f"cannot remove unknown {label} {key!r}")
        del items[key]
    else:
        items[key] = value


def _patch_curve(curve, change):
    if isinstance(change, QuoteChange):
        if not isinstance(curve, NativeCurveRecipe):
            raise ValueError("quote update requires an existing raw quote recipe")
        if change.quote_id not in {quote.quote_id for quote in curve.quotes}:
            raise ValueError("quote update requires an existing named quote")
        return replace(curve, quotes=tuple(
            replace(quote, rate=change.rate) if quote.quote_id == change.quote_id
            else quote for quote in curve.quotes))
    if not isinstance(curve, DatedCurve):
        raise ValueError("discount node update requires an explicit dated curve")
    if change.node_date not in {day for day, _ in curve.knots}:
        raise ValueError("discount node update requires an existing physical node")
    return replace(curve, knots=tuple((day, change.discount if day == change.node_date
                                      else discount) for day, discount in curve.knots))


def apply_source_changes(request: IncrementalRequest, changes: ChangeSet) -> IncrementalRequest:
    """Stage all patches on local values, then validate a single typed source.

    Generation comparison is performed by IncrementalSession before this
    pure source transformation. Removing unknown coordinates fails closed.
    """
    if not changes.updates:
        return request
    first = changes.updates[0]
    if isinstance(first, RequestReplacement):
        if type(first.request) is not type(request):
            raise TypeError("session request type cannot change")
        return first.request

    trades = {trade.trade_id: trade for trade in request.portfolio.trades}
    curves = {curve.curve_id: curve for curve in request.market.curves}
    fixings = dict(request.market.fixings)
    spots = {(spot.base_currency, spot.quote_currency): spot
             for spot in getattr(request, "spots", ())}
    changed_fields = {}
    for change in changes.updates:
        if isinstance(change, TradeChange):
            _upsert(trades, change.trade_id, change.trade, "trade")
        elif isinstance(change, CurveChange):
            _upsert(curves, change.curve_id, change.curve, "curve")
        elif isinstance(change, (QuoteChange, DiscountNodeChange)):
            curves[change.curve_id] = _patch_curve(curves.get(change.curve_id), change)
        elif isinstance(change, FixingChange):
            _upsert(fixings, (change.index, change.fixing_date), change.rate, "fixing")
        elif isinstance(change, SpotChange):
            key = change.spot.base_currency, change.spot.quote_currency
            if key not in spots:
                raise ValueError("spot change must match an existing oriented spot")
            spots[key] = change.spot
            changed_fields["spots"] = tuple(spots.values())
        elif isinstance(change, CreditChange):
            changed_fields["credit"] = change.credit
        else:
            raise TypeError("unsupported source patch")
    return replace(request, portfolio=Portfolio(tuple(trades.values())),
                   market=replace(request.market, curves=tuple(curves.values()), fixings=fixings),
                   **changed_fields)


def _cold(snapshot: IncrementalSnapshot) -> StageExecution:
    request = snapshot.request
    result = run(request) if isinstance(request, AnalyticsRequest) else run_cross_currency_lgm(request)
    # Ordinary run can perform multiple internal quote reboots and repricing
    # calls (e.g. sensitivity). Only its observed invocation is counted here.
    return StageExecution(snapshot.source_digest, result,
                          (StageCount("full_run", 1, 0, "run"),))


def _validate_result(snapshot, candidate):
    if type(candidate) is not StageExecution:
        raise TypeError("stage adapter must return a typed StageExecution")
    if candidate.source_digest != snapshot.source_digest:
        raise ValueError("stage result is not bound to proposed source")
    request, result = snapshot.request, candidate.result
    if isinstance(request, AnalyticsRequest):
        if type(result) is not AnalyticsResult:
            raise TypeError("expected native AnalyticsResult")
        selected = request.analytics
        if ((result.pricing is not None) != selected.pricing
                or (result.sensitivity is not None) != selected.sensitivity
                or (result.xva is not None) != selected.xva
                or (result.simulation is not None) != (
                    selected.simulation or selected.exposure or selected.xva)
                or (result.exposure is not None) != (selected.exposure or selected.xva)):
            raise ValueError("stage result differs from selected analytics")
        if result.pricing is not None and (
                result.pricing.context != request.context
                or tuple(row.trade_id for row in result.pricing.trades) !=
                   tuple(row.trade_id for row in request.portfolio.trades)):
            raise ValueError("stage result trade/context axes differ from source")
        if (result.market.configuration_id != request.market_configuration.configuration_id
                or result.market.discount_roles != tuple(sorted(
                    request.market_configuration.discount_curves.items()))
                or result.market.projection_roles != tuple(sorted(
                    request.market_configuration.projection_curves.items()))
                or result.market.provenance != request.market.provenance
                or result.market.index_conventions != request.market.index_conventions):
            raise ValueError("stage result market routing differs from source")
        sources = {curve.curve_id: curve for curve in request.market.curves}
        built = {curve.curve_id: curve for curve in result.market.built_curves}
        identities = dict(result.market.curve_identities)
        if set(sources) != set(built) or set(sources) != set(identities):
            raise ValueError("stage built curve inventory differs from source")
        if any(curve.resolve(request.context.asof).source_identity != identities[key]
               for key, curve in built.items()):
            raise ValueError("stage curve identity differs from built nodes")
        if any(isinstance(curve, DatedCurve) and curve != built[key]
               for key, curve in sources.items()):
            raise ValueError("stage explicit dated nodes differ from source")
        calibrations = {row.curve_id: row for row in result.market.curve_calibrations}
        recipes = {key: source for key, source in sources.items()
                   if isinstance(source, NativeCurveRecipe)}
        if set(calibrations) != set(recipes):
            raise ValueError("stage recipe calibration inventory differs from source")
        for key, recipe in recipes.items():
            evidence = calibrations[key]
            if (evidence.dependency_identity != identities.get(recipe.discount_curve_id)
                    or {row.quote_key: row.quote for row in evidence.pillars} !=
                       {row.quote_id: row.rate for row in recipe.quotes}):
                raise ValueError("stage calibration quote/dependency receipt differs from source")
        paths, exposure, xva = result.simulation, result.exposure, result.xva
    else:
        if not (type(result) is tuple and len(result) == 3
                and type(result[0]) is ScenarioPaths and type(result[1]) is NativeExposureResult
                and type(result[2]) is NativeXvaResult):
            raise TypeError("expected native cross-currency paths/exposure/XVA tuple")
        paths, exposure, xva = result
    if paths is not None and (
            paths.base_currency != request.context.base_currency
            or paths.grid.calendar_dates[0] != request.context.asof
            or len(paths.path_ids) != request.scenario.path_count
            or paths.index_convention_identity != request.market.index_conventions.identity):
        raise ValueError("stage scenario axes differ from source")
    if exposure is not None and (
            exposure.raw_cube.identity != paths.identity
            or exposure.raw_cube.dates != paths.grid.calendar_dates
            or exposure.raw_cube.trade_ids != tuple(row.trade_id for row in request.portfolio.trades)
            or exposure.observations != request.scenario.observation_dates
            or exposure.assignments.netting_sets != tuple(row.netting_set for row in request.portfolio.trades)):
        raise ValueError("stage exposure axes differ from source")
    if xva is not None and set(xva.by_netting_set) != {
            row.netting_set for row in request.credit.netting_sets}:
        raise ValueError("stage credit netting axes differ from source")


def _retain(candidate: StageExecution, budget: int):
    # Validate *all* returned artifacts even when the retention budget is
    # zero; a mutable or opaque artifact is a protocol violation, not a
    # cache miss. The result itself is immutable as well.
    immutable_storage_bytes(candidate.result, candidate.artifacts)
    result = candidate.result if immutable_storage_bytes(candidate.result) <= budget else None
    selected = {}
    for name, artifact in candidate.artifacts.items():
        proposed = MappingProxyType({**selected, name: artifact})
        if immutable_storage_bytes(result, proposed) <= budget:
            selected[name] = artifact
    frozen = MappingProxyType(selected)
    size = immutable_storage_bytes(result, frozen) if result is not None or selected else 0
    # Account for the artifact-map overhead once, but an empty cache should
    # not prevent retaining a small result allowed by the exact budget.
    if size > budget:
        return None, MappingProxyType({}), 0
    return result, frozen, size


class IncrementalSession:
    """Thread-serial in-process CAS; callers never get a mutable cache handle.

    Default adapter executes the actual existing cold entry point. This is
    an honest safe baseline, not a claim that curves or paths were reused.
    Optional trusted adapters can use source diff and previous immutable
    artifacts. Only an explicit IncrementalFallback triggers a cold run;
    validation or computation failures leave the prior generation untouched.

    The artifact budget bounds the session's retained result/value graph,
    excluding the one input source, current receipt, caller-held results,
    transient calculation memory and allocator/Python runtime overhead.
    """

    def __init__(self, request: IncrementalRequest, *, adapter: StageAdapter | None = None,
                 artifact_budget_bytes: int = 64 * 1024 * 1024):
        self._initialize(request, adapter, artifact_budget_bytes)

    def _initialize(self, request, adapter, artifact_budget_bytes):
        start = perf_counter()
        if type(artifact_budget_bytes) is not int or artifact_budget_bytes < 0:
            raise ValueError("artifact_budget_bytes must be a nonnegative integer")
        if adapter is not None and not callable(getattr(adapter, "prepare", None)):
            raise TypeError("stage adapter requires prepare")
        self._lock = RLock()
        self._busy = False
        self._adapter = adapter
        self._artifact_budget_bytes = artifact_budget_bytes
        snapshot = IncrementalSnapshot(request, generation=0)
        diff = SemanticDiff.between(None, snapshot)
        self._committed, initial = self._execute(snapshot, None, diff, start=start)
        return initial

    @classmethod
    def open(cls, request: IncrementalRequest, *, adapter: StageAdapter | None = None,
             artifact_budget_bytes: int = 64 * 1024 * 1024) -> tuple[IncrementalSession, IncrementalOutcome]:
        """Create a session and return the initial output even if uncached."""
        session = cls.__new__(cls)
        return session, session._initialize(request, adapter, artifact_budget_bytes)

    @property
    def snapshot(self) -> IncrementalSnapshot:
        with self._lock:
            return self._committed.snapshot

    @property
    def result(self):
        """Result if within retention budget; otherwise None."""
        with self._lock:
            return self._committed.result

    @property
    def receipt(self) -> ExecutionReceipt:
        with self._lock:
            return self._committed.receipt

    def _execute(self, snapshot, parent, diff, *, start, force_cold_reason=None):
        reason = force_cold_reason
        discarded = ()
        execution = "cold" if parent is None else "full_fallback"
        if self._adapter is None or reason is not None:
            if parent is not None and reason is None:
                reason = "no incremental stage adapter configured"
            candidate = _cold(snapshot)
        else:
            try:
                candidate = self._adapter.prepare(
                    snapshot, parent.snapshot if parent else None,
                    parent.artifacts if parent else MappingProxyType({}), diff)
                execution = "cold" if parent is None else "incremental"
            except IncrementalFallback as exc:
                reason = str(exc)
                discarded = exc.discarded_stages
                candidate = _cold(snapshot)
        _validate_result(snapshot, candidate)
        if candidate.fallback_reason is not None:
            execution = "cold" if parent is None else "full_fallback"
            reason = candidate.fallback_reason
        retained, artifacts, size = _retain(candidate, self._artifact_budget_bytes)
        receipt = ExecutionReceipt(
            snapshot.generation, snapshot.source_digest,
            parent.snapshot.generation if parent else None,
            parent.snapshot.source_digest if parent else None,
            candidate.stages, execution, reason, perf_counter() - start,
            size, tuple(artifacts), retained is not None, self._artifact_budget_bytes,
            discarded)
        state = _Committed(snapshot, retained, artifacts, receipt)
        return state, IncrementalOutcome(snapshot, candidate.result, diff, receipt)

    def update(self, changes: ChangeSet) -> IncrementalOutcome:
        """Execute atomically, preserving prior state on all failures.

        A genuine source no-op retains its generation. If its result was not
        cached, execute a fresh cold run at that same source/generation.
        """
        if type(changes) is not ChangeSet:
            raise TypeError("update requires typed ChangeSet")
        with self._lock:
            if self._busy:
                raise RuntimeError("recursive incremental session update")
            prior = self._committed
            if changes.expected_generation != prior.snapshot.generation:
                raise StaleGenerationError(
                    f"expected generation {changes.expected_generation}, current is {prior.snapshot.generation}")
            self._busy = True
            start = perf_counter()
            try:
                proposed = (IncrementalSnapshot(
                    apply_source_changes(prior.snapshot.request, changes),
                    generation=prior.snapshot.generation + 1)
                    if changes.updates else prior.snapshot)
                diff = SemanticDiff.between(prior.snapshot, proposed)
                if diff.is_noop:
                    if prior.result is not None:
                        receipt = replace(
                            prior.receipt, parent_generation=prior.snapshot.generation,
                            parent_source_digest=prior.snapshot.source_digest,
                            stages=(StageCount("result", 0, 1, "run"),),
                            execution="no_op", fallback_reason=None, discarded_stages=(),
                            elapsed_seconds=perf_counter() - start)
                        return IncrementalOutcome(prior.snapshot, prior.result, diff, receipt)
                    state, outcome = self._execute(
                        prior.snapshot, prior, diff, start=start,
                        force_cold_reason="unchanged source result exceeds retention budget")
                else:
                    state, outcome = self._execute(proposed, prior, diff, start=start)
                # The single assignment is the publication point; any error
                # above discards proposed source, execution and artifacts.
                self._committed = state
                return outcome
            finally:
                self._busy = False
