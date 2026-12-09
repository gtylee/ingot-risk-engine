"""Transactional dispatch for scoped unchanged-grid native LGM updates.

The ordinary result remains the full trade-level path/exposure/XVA tuple.
The same-grid mark and legal-net stages own all mathematical work; this
module binds their generation receipts and selects explicit cold fallback.
"""
from __future__ import annotations

from dataclasses import replace

from ingot.market.native_inputs import DatedCurve

from .audit import StageCount, StageExecution, source_identity
from .native_lgm_book import (
    SameGridIncompatible, SameGridMarkGeneration, prepare_same_grid_trade_marks,
    update_same_grid_trade_marks,
)
from .net_exposure import (
    NettingReaggregationIncompatible, NettingXvaGeneration, prepare_netting_xva,
    update_netting_xva,
)

_NETTING = "native_same_grid_xva_generation"
_CREDIT = "native_credit_generation"


def _mark_counts(book):
    return (
        StageCount("path_generation", int(not book.paths_reused), int(book.paths_reused),
                   "simulation"),
        StageCount("path_trade_geometry", len(book.geometry_compiled_trade_ids), 0,
                   "compiled swap"),
        StageCount("path_marks", len(book.repriced_trade_ids), len(book.reused_trade_ids),
                   "trade"),
    )


def _net_counts(generation):
    receipt = generation.receipt
    return (
        StageCount("deflated_trade_marks", len(receipt.deflated_trade_ids),
                   len(receipt.reused_deflated_trade_ids), "trade"),
        StageCount("public_cube_assembly", int(receipt.cube_rebuilt),
                   int(not receipt.cube_rebuilt), "immutable cube pair"),
        StageCount("exposure_profiles", len(receipt.reaggregated_netting_sets),
                   len(receipt.reused_netting_sets), "netting set"),
        StageCount("credit_integration", len(receipt.reintegrated_netting_sets),
                   len(receipt.reused_credit_netting_sets), "netting set"),
    )


def _partial_geometry(exc):
    compiled = getattr(exc, "geometry_compiled_trade_ids", ())
    return ((StageCount("path_trade_geometry", len(compiled), 0, "compiled swap"),)
            if compiled else ())


def _execution(snapshot, generation, *, fallback_reason=None, discarded=()):
    if (type(generation) is not NettingXvaGeneration
            or source_identity(generation.request) != snapshot.source_digest):
        raise ValueError("same-grid XVA generation differs from proposed source")
    book = generation.book
    if (type(book) is not SameGridMarkGeneration
            or source_identity(book.request) != snapshot.source_digest
            or book.paths is not generation.paths
            or book.runtime_identity != snapshot.runtime_identity):
        raise ValueError("same-grid mark generation differs from current runtime/source")
    return StageExecution(
        source_digest=snapshot.source_digest,
        result=(generation.paths, generation.exposure, generation.xva),
        stages=(*_mark_counts(book), *_net_counts(generation)),
        artifacts={_NETTING: generation},
        fallback_reason=fallback_reason, discarded_stages=discarded,
    )


def _eligible_for_path_reuse(previous, request, changes):
    sections = set(changes.sections)
    if not sections <= {"portfolio", "credit", "scenario", "market"}:
        return False
    if "market" in sections:
        # Only explicit historical fixing values, never a market calibration
        # or curve/role edit, are pure coupon-input changes for this source.
        old_market = previous.request.market
        if (not changes.fixings.changed or changes.curves.changed
                or changes.market_metadata_changed
                or any(type(curve) is not DatedCurve for curve in request.market.curves)
                or source_identity(replace(old_market, fixings=request.market.fixings))
                    != source_identity(request.market)):
            return False
        keys = set(old_market.fixings) | set(request.market.fixings)
        changed_keys = (key for key in keys
                        if source_identity(old_market.fixings.get(key))
                           != source_identity(request.market.fixings.get(key)))
        if any(day > request.context.asof or (
                day == request.context.asof and request.settings.today_fixing != "historical")
                for _, day in changed_keys):
            return False
    if "scenario" in sections:
        # PFE selection changes aggregation, not the path-generating grid,
        # RNG or model. The stage independently checks actual compatibility.
        return replace(previous.request.scenario,
                       pfe_quantile=request.scenario.pfe_quantile) == request.scenario
    return True


def execute_same_grid_xva(snapshot, previous, artifacts, changes, *,
                          max_cube_bytes, credit_only_fallback):
    """Reuse only authenticated compatible native paths, marks and legal nets.

    A portfolio/credit edit is eligible to attempt reuse, not proof of
    compatibility. The mark stage resolves the actual event grid and roles,
    and the net stage checks exact membership/order and retained values.
    Only their explicit scoped incompatibility exceptions trigger fallback.
    Invalid source, invalid credit or corrupted state propagate to rollback.
    """
    request = snapshot.request
    retained = artifacts.get(_NETTING)
    prior_credit = artifacts.get(_CREDIT)
    if retained is not None:
        if (type(retained) is not NettingXvaGeneration or prior_credit is not None):
            raise TypeError("invalid or ambiguous retained native XVA generation")
        if previous is None or source_identity(retained.request) != previous.source_digest:
            raise ValueError("retained same-grid generation differs from committed parent source")
    elif prior_credit is not None and changes.sections == ("credit",):
        # Keep the earlier exact phase-one shortcut for full native lanes
        # outside the new term/FX mark cache or workspace budget.
        return credit_only_fallback(snapshot, previous, artifacts, changes)

    # Cap total logical raw-mark storage before pricing. The block-backed
    # net stage separately bounds additional changed-row/scratch workspace,
    # and the session budgets unique retained owners. Neither gate is RSS.
    raw_budget = max_cube_bytes
    discarded = ()
    reason = None
    if retained is not None:
        if _eligible_for_path_reuse(previous, request, changes):
            try:
                book = update_same_grid_trade_marks(
                    retained.book, request, max_raw_cube_bytes=raw_budget)
            except SameGridIncompatible as exc:
                reason = f"same-grid path reuse incompatible: {exc}"
                discarded = _partial_geometry(exc)
            else:
                try:
                    generation = update_netting_xva(
                        retained, book, max_cube_bytes=max_cube_bytes)
                except NettingReaggregationIncompatible as exc:
                    reason = f"same-grid net reuse incompatible: {exc}"
                    # We did actual mark work before failing the net gate.
                    # Disclose discarded work; don't silently keep partially
                    # repriced rows under a newly generated source.
                    discarded = _mark_counts(book)
                else:
                    return _execution(snapshot, generation)
        else:
            reason = "noncredit source changed outside portfolio; complete path valuation required"
    elif previous is not None:
        reason = "compatible same-grid XVA generation not retained; complete valuation required"

    # A valid changed grid/model/market deserves a complete ordinary
    # calculation and a freshly compatible mark/net generation. Do not
    # reuse a seeded stream merely because the RNG seed is the same.
    try:
        book = prepare_same_grid_trade_marks(
            request, max_raw_cube_bytes=raw_budget)
    except SameGridIncompatible as exc:
        discarded = (*discarded, *_partial_geometry(exc))
        reason = (reason + "; " if reason else "") + f"same-grid preparation unavailable: {exc}"
    else:
        try:
            generation = prepare_netting_xva(book, max_cube_bytes=max_cube_bytes)
        except NettingReaggregationIncompatible as exc:
            discarded = (*discarded, *_mark_counts(book))
            reason = (reason + "; " if reason else "") + f"same-grid net preparation unavailable: {exc}"
        else:
            return _execution(snapshot, generation, fallback_reason=reason, discarded=discarded)

    # Preserve the actual native full result and exact phase-one credit
    # generation, even if the additional same-grid mark cache isn't in scope.
    result = credit_only_fallback(snapshot, previous, {}, changes)
    return replace(result, fallback_reason=reason, discarded_stages=discarded)


__all__ = ["execute_same_grid_xva"]
