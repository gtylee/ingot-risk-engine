"""Opt-in immutable same-grid updates of exact native IRS/FX compression plans."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from ingot.conventions.runtime import quantlib_runtime_identity
from ingot.domain.analytics_request import Portfolio, ValuationSettings
from ingot.domain.context import ValuationContext
from ingot.domain.trades import Swap, FXForward
from ingot.errors import UnsupportedAnalyticsError
from ingot.market.native_inputs import MarketConfiguration
from ingot.portfolio_compression.compiler import (
    _Compiler, _GEOMETRY_FIELDS, _audit_row_limit, prepare_compressed_portfolio,
)
from ingot.portfolio_compression.contracts import (
    CashflowBucket, CompressedPortfolio, PricingBucket, PricingShapeKey, TradeBucketAudit,
    _representative_flow,
)
from ingot.portfolio_compression.incremental_totals import verify_incremental_totals
from ingot.portfolio_compression.source import CompressionSource


_DEFAULT_AUDIT_BYTES = 512 * 1024**2
_ARRAYS = ("bucket_ids", "leg_numbers", "cashflow_numbers", "constants", "rate_slopes")
_DTYPES = (np.uint32, np.uint32, np.uint32, np.float64, np.float64)
_UPDATE_SEAL = object()


@dataclass(frozen=True, slots=True)
class CompressionUpdateReceipt:
    """Actual compiler and coefficient-group work, not simulated path work."""
    mode: str
    compiled_trades: int
    reused_trades: int
    added_trades: int
    replaced_trades: int
    deleted_trades: int
    rebuilt_contract_buckets: int
    reused_contract_buckets: int
    removed_contract_buckets: int
    rebuilt_pricing_shapes: int
    reused_pricing_shapes: int
    removed_pricing_shapes: int
    same_grid: bool
    fallback_reason: str | None
    touched_pricing_shapes: frozenset[PricingShapeKey]
    preflight_compiled_trades: int = 0


@dataclass(frozen=True, slots=True, init=False)
class CompressionUpdate:
    """Exact ordinary compressed plan plus an immutable reuse/runtime receipt.

    The audit is still one compact row per original live contribution; this
    never supplies native per-trade marks. Execution remains the existing
    opt-in float64 net-only engine (not native ORE float32 report parity).
    """
    portfolio: CompressedPortfolio
    runtime_identity: str
    receipt: CompressionUpdateReceipt
    _geometry_counts: tuple = field(repr=False)

    def __init__(self, *, portfolio, runtime_identity, receipt, geometry_counts, seal):
        if seal is not _UPDATE_SEAL:
            raise ValueError("incremental compression state requires verified preparation")
        object.__setattr__(self, "portfolio", portfolio)
        object.__setattr__(self, "runtime_identity", runtime_identity)
        object.__setattr__(self, "receipt", receipt)
        object.__setattr__(self, "_geometry_counts", geometry_counts)


def _geometry(trade):
    if isinstance(trade, Swap):
        for leg in trade.legs:
            yield tuple(getattr(leg, name) for name in _GEOMETRY_FIELDS)


def _grid_descriptor(keys, asof: date):
    """Conservative exact event/role/horizon coordinates independent of model."""
    dates, projections = set(), set()
    horizon = asof
    for key in keys:
        dates.add(key.payment_date)
        horizon = max(horizon, key.payment_date)
        if key.index is not None:
            projections.add((key.currency, key.index, key.projection_curve))
            if key.fixing_date > asof:
                dates.add(key.fixing_date)
            horizon = max(horizon, key.index_maturity_date)
    return frozenset(dates), frozenset(projections), horizon


def _source_geometry_receipt(source):
    # Preserve legacy cold plan identity, which includes repr order of source
    # mappings. A reordered mapping may be economically identical but is not
    # an exact unchanged caller-source receipt.
    return repr((source.context, source.market_configuration, source.fixings, source.settings))


def _validate_capacity(portfolio, max_audit_bytes):
    if type(portfolio) is not Portfolio:
        raise TypeError("incremental compression requires typed Portfolio")
    if type(max_audit_bytes) is not int or max_audit_bytes <= 0:
        raise ValueError("compression audit byte cap must be a positive integer")
    if any(not isinstance(trade, (Swap, FXForward)) for trade in portfolio.trades):
        raise UnsupportedAnalyticsError("incremental compression supports only local term IRS and deliverable FX")
    _audit_row_limit(len(portfolio.trades), max_audit_bytes)


def _guard_runtime(runtime):
    if quantlib_runtime_identity() != runtime:
        raise UnsupportedAnalyticsError("QuantLib runtime changed during compression preparation")


def _state(plan, runtime, receipt, geometry_counts):
    if len(geometry_counts) != plan.schedule_geometry_count:
        raise ValueError("incremental schedule geometry receipt differs from compiled portfolio")
    _guard_runtime(runtime)
    return CompressionUpdate(portfolio=plan, runtime_identity=runtime, receipt=receipt,
                             geometry_counts=tuple(geometry_counts.items()), seal=_UPDATE_SEAL)


def _classify(old, new):
    old_by_id = {trade.trade_id: (i, trade) for i, trade in enumerate(old)}
    new_ids = {trade.trade_id for trade in new}
    old_indices, changed, replaced, added = [], [], 0, 0
    legal = {}
    for i, trade in enumerate(new):
        if legal.setdefault(trade.netting_set, trade.counterparty) != trade.counterparty:
            raise ValueError("a legal netting set cannot mix counterparties")
        prior = old_by_id.get(trade.trade_id)
        # Equality alone misses representation changes (e.g. signed zero).
        # Identical immutable objects are the common fast no-op path.
        if prior is not None and (prior[1] is trade or
                (prior[1] == trade and repr(prior[1]) == repr(trade))):
            old_indices.append(prior[0])
        else:
            old_indices.append(None)
            changed.append(i)
            if prior is None:
                added += 1
            else:
                replaced += 1
    deleted = [i for i, trade in enumerate(old) if trade.trade_id not in new_ids]
    unchanged = [i for i in old_indices if i is not None]
    return (old_indices, changed, deleted, added, replaced, tuple(legal),
            unchanged == sorted(unchanged))


def _cold(source, runtime, limit, *, previous=None, diff=None, reason=None, preflight=0):
    plan = prepare_compressed_portfolio(
        source.portfolio, context=source.context, market_configuration=source.market_configuration,
        fixings=source.fixings, settings=source.settings, max_audit_bytes=limit)
    old_keys = set() if previous is None else {b.key for b in previous.buckets}
    old_shapes = set() if previous is None else {b.key for b in previous.pricing_buckets}
    keys, shapes = {b.key for b in plan.buckets}, {b.key for b in plan.pricing_buckets}
    added, replaced, deleted = (len(source.portfolio.trades), 0, 0) if diff is None else (
        diff[3], diff[4], len(diff[2]))
    same_grid = (previous is not None and _grid_descriptor(old_keys, previous.source.context.asof)
                 == _grid_descriptor(keys, source.context.asof))
    receipt = CompressionUpdateReceipt(
        mode="cold", compiled_trades=len(source.portfolio.trades)+preflight, reused_trades=0,
        added_trades=added, replaced_trades=replaced, deleted_trades=deleted,
        rebuilt_contract_buckets=len(keys), reused_contract_buckets=0,
        removed_contract_buckets=len(old_keys-keys), rebuilt_pricing_shapes=len(shapes),
        reused_pricing_shapes=0, removed_pricing_shapes=len(old_shapes-shapes),
        same_grid=bool(same_grid and reason not in {"quantlib_runtime_changed", "unbound_previous_runtime",
                                                   "source_conventions_changed"}),
        fallback_reason=reason, touched_pricing_shapes=frozenset(old_shapes|shapes),
        preflight_compiled_trades=preflight)
    counts = Counter(key for trade in source.portfolio.trades for key in _geometry(trade))
    return _state(plan, runtime, receipt, counts)


def prepare_incremental_compression(
    portfolio: Portfolio, *, context: ValuationContext,
    market_configuration: MarketConfiguration, fixings,
    settings: ValuationSettings = ValuationSettings(), max_audit_bytes: int = _DEFAULT_AUDIT_BYTES,
) -> CompressionUpdate:
    """Capture actual QL runtime and a cold exact plan for subsequent edits."""
    _validate_capacity(portfolio, max_audit_bytes)
    runtime = quantlib_runtime_identity()
    source = CompressionSource(portfolio, context, market_configuration, fixings, settings)
    return _cold(source, runtime, max_audit_bytes)


def _changed_compiler(source, changed, limit):
    compiler = _Compiler(source, max_audit_bytes=limit)
    for i in changed:
        compiler.add(source.portfolio.trades[i])
    return compiler


def _audit_arrays(audit):
    return tuple(getattr(audit, name) for name in _ARRAYS)


def _compiler_arrays(compiler):
    return tuple(np.asarray(value, dtype=dtype) for value, dtype in zip(
        (compiler.members, compiler.legs, compiler.flows, compiler.constants, compiler.slopes),
        _DTYPES, strict=True))


def _copy_audit(previous, source, old_indices, changed, compiler, limit):
    """Copy unchanged CSR rows by contiguous runs; compile only changed sources."""
    old_audit = previous.audit
    union = [bucket.key for bucket in previous.buckets]
    union_index = {key: i for i, key in enumerate(union)}
    local_ids = []
    for key in compiler.keys:
        if key not in union_index:
            union_index[key] = len(union)
            union.append(key)
        local_ids.append(union_index[key])
    if len(union) > np.iinfo(np.uint32).max:
        raise ValueError("compression bucket count exceeds uint32 audit capacity")
    changed_lookup = {i: j for j, i in enumerate(changed)}
    old_offsets = old_audit.offsets
    new_offsets = np.asarray(compiler.offsets, dtype=np.uint64)
    counts = np.fromiter((
        int(old_offsets[idx+1]-old_offsets[idx]) if idx is not None else
        int(new_offsets[changed_lookup[i]+1]-new_offsets[changed_lookup[i]])
        for i, idx in enumerate(old_indices)), dtype=np.uint64, count=len(old_indices))
    offsets = np.concatenate((np.array([0], dtype=np.uint64), np.cumsum(counts, dtype=np.uint64)))
    total = int(offsets[-1])
    rows_allowed = _audit_row_limit(len(old_indices), limit)
    if rows_allowed is not None and total > rows_allowed:
        raise ValueError("compression audit byte cap exceeded")
    if not total:
        raise UnsupportedAnalyticsError("compression requires live contractual payments")
    arrays = tuple(np.empty(total, dtype=dtype) for dtype in _DTYPES)
    old_arrays = _audit_arrays(old_audit)
    changed_arrays = _compiler_arrays(compiler)
    changed_arrays = (np.asarray(local_ids, dtype=np.uint32)[changed_arrays[0]], *changed_arrays[1:])
    i = 0
    while i < len(old_indices):
        idx = old_indices[i]
        updated = idx is None
        start = changed_lookup[i] if updated else idx
        j = i+1
        while j < len(old_indices):
            following = old_indices[j]
            if updated:
                if following is not None or changed_lookup[j] != start+j-i:
                    break
            elif following != start+j-i:
                break
            j += 1
        src_offsets = new_offsets if updated else old_offsets
        src_arrays = changed_arrays if updated else old_arrays
        lo, hi = int(src_offsets[start]), int(src_offsets[start+j-i])
        dst = slice(int(offsets[i]), int(offsets[j]))
        for target, values in zip(arrays, src_arrays, strict=True):
            target[dst] = values[lo:hi]
        i = j
    # Cold compiler assigns bucket IDs on first appearance in source row
    # order. Remap after additions/deletions/moves without relying on old IDs.
    first = np.full(len(union), total, dtype=np.int64)
    members = arrays[0]
    for start in range(0, total, 262144):
        stop = min(start+262144, total)
        np.minimum.at(first, members[start:stop], np.arange(start, stop, dtype=np.int64))
    active = np.flatnonzero(first < total)
    order = active[np.argsort(first[active], kind="stable")]
    remap = np.empty(len(union), dtype=np.uint32)
    remap[order] = np.arange(len(order), dtype=np.uint32)
    members[:] = remap[members]
    keys = tuple(union[i] for i in order)
    audit = TradeBucketAudit(tuple(t.trade_id for t in source.portfolio.trades), offsets, *arrays)
    return keys, audit


def _updated_geometry(previous, source, diff):
    counts = Counter(dict(previous._geometry_counts))
    old_trades = previous.portfolio.source.portfolio.trades
    new_trades = source.portfolio.trades
    changed, deleted = diff[1], diff[2]
    old_by_id = {trade.trade_id: trade for trade in old_trades}
    removed = [old_trades[i] for i in deleted]
    removed.extend(old_by_id[new_trades[i].trade_id] for i in changed
                   if new_trades[i].trade_id in old_by_id)
    for trade in removed:
        counts.subtract(_geometry(trade))
    for i in changed:
        counts.update(_geometry(new_trades[i]))
    if any(value < 0 for value in counts.values()):
        raise ValueError("incremental schedule geometry count underflow")
    return +counts


def _incremental_plan(previous, source, keys, audit, legal, geometry_counts):
    prior = previous.portfolio
    proof = verify_incremental_totals(prior, audit, keys, source=source, shape_for=PricingShapeKey.from_contract)
    old_buckets = {bucket.key: bucket for bucket in prior.buckets}
    old_shapes = {bucket.key: bucket for bucket in prior.pricing_buckets}
    buckets = tuple(CashflowBucket(key,*total) if key in proof.rebuilt_contract_keys else old_buckets[key]
                    for key,total in zip(proof.keys,proof.contract_totals,strict=True))
    pricing = tuple(PricingBucket(key,*total) if key in proof.rebuilt_pricing_keys else old_shapes[key]
                    for key,total in zip(proof.pricing_keys,proof.pricing_totals,strict=True))
    flows = tuple(_representative_flow(bucket.key,i) for i,bucket in enumerate(buckets)
                  if bucket.key.kind != "fx_delivery")
    payments = tuple(sorted({key.payment_date for key in keys if key.kind=="fx_delivery"}))
    plan = CompressedPortfolio._from_verified_update(
        source,buckets,pricing,proof.membership,audit,legal,flows,payments,len(geometry_counts),proof)
    removed_buckets = set(old_buckets)-set(keys)
    removed_shapes = set(old_shapes)-set(proof.pricing_keys)
    return plan, proof, removed_buckets, removed_shapes


def update_compressed_portfolio(
    previous: CompressionUpdate | CompressedPortfolio, portfolio: Portfolio, *,
    context: ValuationContext | None = None, market_configuration: MarketConfiguration | None = None,
    fixings=None, settings: ValuationSettings | None = None,
    max_audit_bytes: int = _DEFAULT_AUDIT_BYTES,
) -> CompressionUpdate:
    """Update exact source edits on a retained event grid; otherwise cold compile.

    Source values default to the prior request. Changed conventions, global QL
    runtime, grid/date/role geometry or source trade ordering cause explicit cold
    fallback. Total old membership rows are never valued as synthetic trades.
    Changed groups use complete ordered fsum; untouched arithmetic is proven by
    byte-equal ordered original contributions. Retained audit bytes are capped;
    this is not a peak-memory cap. No-op returns the identical compiled plan.
    """
    if type(previous) not in {CompressionUpdate, CompressedPortfolio} or type(portfolio) is not Portfolio:
        raise TypeError("incremental compression requires a verified plan and typed Portfolio")
    prior = previous.portfolio if type(previous) is CompressionUpdate else previous
    old = prior.source
    source = CompressionSource(portfolio, old.context if context is None else context,
        old.market_configuration if market_configuration is None else market_configuration,
        old.fixings if fixings is None else fixings, old.settings if settings is None else settings)
    _validate_capacity(portfolio, max_audit_bytes)
    runtime = quantlib_runtime_identity()
    diff = _classify(old.portfolio.trades, portfolio.trades)
    old_indices, changed, deleted, added, replaced, legal, ordered = diff
    reason = None
    if type(previous) is not CompressionUpdate:
        reason = "unbound_previous_runtime"
    elif previous.runtime_identity != runtime:
        reason = "quantlib_runtime_changed"
    elif _source_geometry_receipt(old) != _source_geometry_receipt(source):
        reason = "source_conventions_changed"
    elif not ordered:
        reason = "source_trade_order_changed"
    if reason:
        return _cold(source,runtime,max_audit_bytes,previous=prior,diff=diff,reason=reason)
    if not changed and not deleted:
        if prior.audit.retained_bytes > max_audit_bytes:
            raise ValueError("compression audit byte cap exceeded")
        receipt = CompressionUpdateReceipt(
            mode="noop",compiled_trades=0,reused_trades=len(portfolio.trades),added_trades=0,
            replaced_trades=0,deleted_trades=0,rebuilt_contract_buckets=0,
            reused_contract_buckets=len(prior.buckets),removed_contract_buckets=0,
            rebuilt_pricing_shapes=0,reused_pricing_shapes=len(prior.pricing_buckets),
            removed_pricing_shapes=0,same_grid=True,fallback_reason=None,touched_pricing_shapes=frozenset())
        return _state(prior,runtime,receipt,dict(previous._geometry_counts))
    compiler = _changed_compiler(source,changed,max_audit_bytes)
    keys,audit = _copy_audit(prior,source,old_indices,changed,compiler,max_audit_bytes)
    if _grid_descriptor(keys, source.context.asof) != _grid_descriptor(
            (b.key for b in prior.buckets), prior.source.context.asof):
        return _cold(source,runtime,max_audit_bytes,previous=prior,diff=diff,
                     reason="source_event_grid_changed",preflight=len(changed))
    counts = _updated_geometry(previous,source,diff)
    plan,proof,removed_buckets,removed_shapes = _incremental_plan(previous,source,keys,audit,legal,counts)
    receipt = CompressionUpdateReceipt(
        mode="incremental",compiled_trades=len(changed),reused_trades=len(portfolio.trades)-len(changed),
        added_trades=added,replaced_trades=replaced,deleted_trades=len(deleted),
        rebuilt_contract_buckets=len(proof.rebuilt_contract_keys),
        reused_contract_buckets=len(keys)-len(proof.rebuilt_contract_keys),
        removed_contract_buckets=len(removed_buckets),rebuilt_pricing_shapes=len(proof.rebuilt_pricing_keys),
        reused_pricing_shapes=len(proof.pricing_keys)-len(proof.rebuilt_pricing_keys),
        removed_pricing_shapes=len(removed_shapes),same_grid=True,fallback_reason=None,
        touched_pricing_shapes=proof.rebuilt_pricing_keys|removed_shapes)
    return _state(plan,runtime,receipt,counts)


__all__ = ["CompressionUpdate", "CompressionUpdateReceipt", "prepare_incremental_compression",
           "update_compressed_portfolio"]
