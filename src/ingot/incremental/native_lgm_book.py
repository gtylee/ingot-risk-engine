"""Exact same-event-grid native LGM trade-mark generations.

Local fixed/indexed-term swaps and contract-date deliverable FX only. No
scenario market or QuantLib handle survives publication. Each live trade owns
one immutable float64 [date,path] mark; an amendment shares unaltered row
owners with the parent, not a parent generation or a history of deleted rows.
The session's retained-byte budget also counts public raw/deflated cubes.

Any changed model, curve source, factor, fixing convention, valuation settings
or exact event/role grid signals a complete native fallback. Actual historical
fixing values are coupon inputs, not Gaussian path inputs. Complete coupon
binding is performed for changed economics. For unchanged economics the
retained producer-compiled ledger and consumed fixing receipts prove the
same geometry, including shared index periods; only affected swaps rebind.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Mapping

from ingot.cashflows.native_path_book import NativeSwapPathBook
from ingot.conventions.runtime import quantlib_runtime_identity
from ingot.domain.cashflows import CashflowSpec
from ingot.domain.trades import Swap, FXForward
from ingot.errors import UnsupportedAnalyticsError
from ingot.exposure.array_storage import Float64Array
from ingot.exposure.native import validate_credit_coverage
from ingot.market.native_inputs import DatedCurve
from ingot.native_cross_currency import (
    CrossCurrencyLgmRequest, prepare_cross_currency_source, _prepare_cross_currency_market_from_book,
)
from ingot.native_coupon_bindings import (
    bind_native_swap_paths, native_swap_fixing_days, select_native_coupon_bindings,
)
from ingot.native_scenarios import _bindings, _counterparty_assignments
from ingot.scenario_pricing.lgm_fx import price_lgm_fx_forward
from ingot.scenario_pricing.lgm_swap_paths import price_lgm_swap_path_marks
from ingot.simulation.paths import ScenarioPaths

from .audit import source_identity
from .native_lgm_mark_sources import (
    TradeMarkSource, changed_consumed_fixings, economic_receipts, group_cashflows, mark_sources,
    projected_today_fixing_changed,
)


class SameGridIncompatible(UnsupportedAnalyticsError):
    """Legitimate incompatibility: evaluate the full native request instead."""

    def __init__(self, message: str, *, geometry_compiled_trade_ids: tuple[str, ...] = ()):
        super().__init__(message)
        self.geometry_compiled_trade_ids = tuple(geometry_compiled_trade_ids)


@dataclass(frozen=True, slots=True, init=False)
class SameGridMarkGeneration:
    """Trusted producer-owned current request, paths and immutable trade marks."""

    request: CrossCurrencyLgmRequest = field(repr=False)
    paths: ScenarioPaths = field(repr=False)
    marks: Mapping[str, Float64Array] = field(repr=False)
    mark_sources: Mapping[str, TradeMarkSource] = field(repr=False)
    compiled_cashflows: Mapping[str, tuple[CashflowSpec, ...]] = field(repr=False)
    source_digest: str
    path_source_digest: str
    runtime_identity: str
    geometry_compiled_trade_ids: tuple[str, ...]
    repriced_trade_ids: tuple[str, ...]
    reused_trade_ids: tuple[str, ...]
    deleted_trade_ids: tuple[str, ...]
    paths_reused: bool

    def __init__(self, *args, **kwargs):
        raise TypeError("same-grid mark generations must come from the native source API")

    @property
    def raw_mark_bytes(self) -> int:
        return sum(row.nbytes for row in self.marks.values())


def _check_budget(max_raw_cube_bytes):
    if max_raw_cube_bytes is not None and (type(max_raw_cube_bytes) is not int or max_raw_cube_bytes < 1):
        raise ValueError("same-grid raw mark budget must be a positive integer or None")


def _require_budget(request, dates, max_raw_cube_bytes, *, geometry_compiled_trade_ids=()):
    total = len(request.portfolio.trades) * len(dates) * request.scenario.path_count * 8
    if max_raw_cube_bytes is not None and total > max_raw_cube_bytes:
        raise SameGridIncompatible("exact trade-mark cube exceeds the same-grid raw mark byte budget",
                                   geometry_compiled_trade_ids=geometry_compiled_trade_ids)


def _require_scope(request):
    if type(request) is not CrossCurrencyLgmRequest:
        raise SameGridIncompatible("same-grid marks require the native cross-currency derivative request")
    if any(type(curve) is not DatedCurve for curve in request.market.curves):
        raise SameGridIncompatible("same-grid markets require explicit dated curve sources")
    for trade in request.portfolio.trades:
        if type(trade) not in (Swap, FXForward):
            raise SameGridIncompatible("same-grid marks support local term swaps and deliverable FX only")
        if isinstance(trade, Swap) and any(
                request.market.index_conventions.resolve(leg.index).overnight
                for leg in trade.legs if leg.leg_type == "float"):
            raise SameGridIncompatible("overnight path coupons require full native valuation")
    validate_credit_coverage(credit=request.credit, assignments=_counterparty_assignments(request),
                             asof=request.context.asof)


def _path_source(request):
    scenario = request.scenario
    # Include all actual typed sources, even unused curves or roles. PFE is
    # only a downstream reducer; historical fixings enter the coupon binder.
    return source_identity((
        "native-same-grid-path-source-v1", request.context,
        replace(request.market, fixings={}), request.market_configuration,
        request.model, request.spots, request.settings, scenario.observation_dates,
        scenario.path_count, scenario.seed,
    ))


def _require_runtime(expected):
    if quantlib_runtime_identity() != expected:
        raise ValueError("QuantLib runtime changed since same-grid marks; reopen from a stable runtime")


def _publish(request, paths, marks, sources, compiled_cashflows, *, path_source_digest, runtime_identity,
             previous, repriced, geometry_compiled_trade_ids):
    ids = tuple(trade.trade_id for trade in request.portfolio.trades)
    shape = (len(paths.grid.calendar_dates), len(paths.path_ids))
    swap_ids = tuple(trade.trade_id for trade in request.portfolio.trades if isinstance(trade,Swap))
    if (set(marks) != set(ids) or set(sources) != set(ids)
            or set(compiled_cashflows) != set(swap_ids)
            or any(type(row) is not Float64Array or row.shape != shape for row in marks.values())
            or any(type(row) is not TradeMarkSource for row in sources.values())
            or not set(repriced) <= set(ids)
            or not set(geometry_compiled_trade_ids) <= set(ids)):
        raise ValueError("native same-grid marks do not match the complete current request")
    deleted = () if previous is None else tuple(tid for tid in previous.marks if tid not in marks)
    reused = tuple(tid for tid in ids if tid not in repriced)
    if (previous is None and reused or previous is not None and (
            paths is not previous.paths
            or any(marks[tid] is not previous.marks[tid] for tid in reused))):
        raise ValueError("native same-grid lineage does not match the actual retained objects")
    if (previous is None or compiled_cashflows is not previous.compiled_cashflows) and any(
            type(rows) is not tuple or not rows or any(type(row) is not CashflowSpec or row.trade_id != tid
                                                     for row in rows)
            for tid,rows in compiled_cashflows.items()):
        raise ValueError("retained native coupon geometry differs from current swap identities")
    request_digest = source_identity(request)
    _require_runtime(runtime_identity)
    result = object.__new__(SameGridMarkGeneration)
    for name, value in (
            ("request", request), ("paths", paths),
            ("marks", MappingProxyType({tid:marks[tid] for tid in ids})),
            ("mark_sources", MappingProxyType({tid:sources[tid] for tid in ids})),
            ("compiled_cashflows", MappingProxyType({tid:compiled_cashflows[tid] for tid in swap_ids})),
            ("source_digest", request_digest), ("path_source_digest", path_source_digest),
            ("runtime_identity", runtime_identity),
            ("geometry_compiled_trade_ids", tuple(geometry_compiled_trade_ids)),
            ("repriced_trade_ids", tuple(tid for tid in ids if tid in repriced)),
            ("reused_trade_ids", reused), ("deleted_trade_ids", deleted),
            ("paths_reused", previous is not None)):
        object.__setattr__(result, name, value)
    return result


def _require_generation(previous):
    if type(previous) is not SameGridMarkGeneration:
        raise TypeError("trusted native same-grid mark generation required")
    if (source_identity(previous.request) != previous.source_digest
            or _path_source(previous.request) != previous.path_source_digest
            or tuple(previous.marks) != tuple(trade.trade_id for trade in previous.request.portfolio.trades)
            or tuple(previous.mark_sources) != tuple(previous.marks)
            or tuple(previous.compiled_cashflows) != tuple(trade.trade_id for trade in previous.request.portfolio.trades
                                                          if isinstance(trade,Swap))):
        raise ValueError("retained same-grid generation differs from its request/lineage")
    _require_runtime(previous.runtime_identity)


def _evaluate(request, prepared, book, forwards, *, runtime_identity, path_source_digest,
              economics, previous, geometry_compiled_trade_ids):
    if previous is None:
        market, _samples = prepared.generate()
    else:
        if not prepared.matches_paths(previous.paths):
            raise SameGridIncompatible("compiled fixing/payment grid, projection roles or curve query horizon changed",
                                       geometry_compiled_trade_ids=geometry_compiled_trade_ids)
        market = prepared.bind_paths(previous.paths)
    flows = book.term_cashflows
    bindings = _bindings(request, flows, market) if flows else None
    sources = mark_sources(request.portfolio.trades, request.context.asof, bindings, economics)
    changed = tuple(tid for tid, source in sources.items()
                    if previous is None or previous.mark_sources.get(tid) != source)
    changed_set = set(changed)
    marks = {tid: previous.marks[tid] for tid in sources if tid not in changed_set}
    priced = {}
    changed_flows = tuple(flow for flow in flows if flow.trade_id in changed_set)
    if changed_flows:
        selected = select_native_coupon_bindings(bindings, flows=changed_flows, as_swaps=True)
        priced.update(price_lgm_swap_path_marks(selected).marks)
    for trade in forwards:
        if trade.trade_id in changed_set:
            priced[trade.trade_id] = price_lgm_fx_forward(trade, trade.maturity, market)
    if set(priced) != changed_set:
        raise ValueError("same-grid changed marks differ from actual changed trade set")
    shape = (len(market.paths.grid.calendar_dates), len(market.paths.path_ids))
    marks.update({tid:Float64Array.from_values(row, shape, name=f"mark {tid}") for tid,row in priced.items()})
    return _publish(request, market.paths, marks, sources, group_cashflows(flows), path_source_digest=path_source_digest,
                    runtime_identity=runtime_identity, previous=previous, repriced=changed_set,
                    geometry_compiled_trade_ids=geometry_compiled_trade_ids)


def prepare_same_grid_trade_marks(request: CrossCurrencyLgmRequest, *,
                                  max_raw_cube_bytes: int | None = None) -> SameGridMarkGeneration:
    """Cold exact preparation of one compatible local term swap/FX portfolio."""
    _check_budget(max_raw_cube_bytes)
    runtime = quantlib_runtime_identity()
    _require_scope(request)
    # Explicit observations are a rigorous lower bound on the compiled grid.
    # Reject a certainly oversized book before allocating the path-ID axis.
    _require_budget(request, request.scenario.observation_dates, max_raw_cube_bytes)
    path_source = _path_source(request)
    economics = economic_receipts(request)
    prepared, book, forwards = prepare_cross_currency_source(request)
    _require_runtime(runtime)
    compiled = tuple(trade.trade_id for trade in request.portfolio.trades if isinstance(trade, Swap))
    _require_budget(request, prepared.grid.calendar_dates, max_raw_cube_bytes, geometry_compiled_trade_ids=compiled)
    return _evaluate(request, prepared, book, forwards, runtime_identity=runtime,
                     path_source_digest=path_source, economics=economics, previous=None,
                     geometry_compiled_trade_ids=compiled)


def _update_historical_fixings(previous, request, economics, path_source, max_raw_cube_bytes):
    """Exact same trade economics: only observed fixing values may differ."""
    changed = changed_consumed_fixings(request, previous)
    _require_budget(request, previous.paths.grid.calendar_dates, max_raw_cube_bytes)
    if not changed:
        # The compile proof is unchanged, including *absence* of any unused
        # historical date. Publish the actual new request/source receipt.
        return _publish(request, previous.paths, previous.marks, previous.mark_sources,
                        previous.compiled_cashflows, path_source_digest=path_source,
                        runtime_identity=previous.runtime_identity, previous=previous,
                        repriced=set(), geometry_compiled_trade_ids=())
    # Recreate the conditional market with the COMPLETE retained event/role
    # ledger. Pruning it to affected coupons could lose a projection role or
    # a grid event. No QuantLib schedule is compiled and no paths are drawn.
    flows = tuple(row for trade in request.portfolio.trades if isinstance(trade,Swap)
                  for row in previous.compiled_cashflows[trade.trade_id])
    prepared,_forwards = _prepare_cross_currency_market_from_book(request,NativeSwapPathBook(flows,()))
    _require_runtime(previous.runtime_identity)
    if not prepared.matches_paths(previous.paths):
        raise SameGridIncompatible("retained historical fixing ledger differs from exact native path source")
    market = prepared.bind_paths(previous.paths)
    affected = set(changed)
    trades = tuple(trade for trade in request.portfolio.trades if trade.trade_id in affected)
    selected = tuple(row for trade in trades for row in previous.compiled_cashflows[trade.trade_id])
    registry = request.market.index_conventions
    bindings = bind_native_swap_paths(selected,market,
        fixing_days_by_leg=native_swap_fixing_days(trades,registry), fixings=request.market.fixings,
        today_fixing=request.settings.today_fixing,index_conventions=registry)
    sources = mark_sources(trades,request.context.asof,bindings,economics)
    # The first complete bind proved consistent shared index/date periods.
    # Fixing rates cannot alter those periods or the read set. Check the
    # selected binding's actual geometry against that prior proof before work.
    for tid,source in sources.items():
        old = previous.mark_sources[tid]
        if (source.geometry_identity != old.geometry_identity
                or tuple(row[:2] for row in source.fixing_values) != tuple(row[:2] for row in old.fixing_values)):
            raise ValueError("historical correction changed retained swap coupon geometry or dependency keys")
    priced = price_lgm_swap_path_marks(bindings).marks
    if set(priced) != affected:
        raise ValueError("historical correction mark rows differ from actual affected swaps")
    shape = (len(previous.paths.grid.calendar_dates), len(previous.paths.path_ids))
    marks = dict(previous.marks)
    marks.update({tid:Float64Array.from_values(row,shape,name=f"mark {tid}") for tid,row in priced.items()})
    return _publish(request, previous.paths, marks, {**previous.mark_sources, **sources},
                    previous.compiled_cashflows, path_source_digest=path_source,
                    runtime_identity=previous.runtime_identity, previous=previous,
                    repriced=affected, geometry_compiled_trade_ids=())


def update_same_grid_trade_marks(previous: SameGridMarkGeneration, request: CrossCurrencyLgmRequest, *,
                                 max_raw_cube_bytes: int | None = None) -> SameGridMarkGeneration:
    """Reuse exact paths and unchanged raw mark owners, or explicitly require cold.

    No path reuse is inferred from the seed. Complete new geometry is compiled
    for amendments/additions/deletions. Pure credit/assignment/reordering/PFE
    edits and historical fixing corrections prove unchanged trade economics
    directly. Only affected retained coupon ledgers are rebound, and unused
    fixing edits need no geometry work at all. Failed candidates cannot mutate
    the parent.
    """
    _check_budget(max_raw_cube_bytes)
    _require_generation(previous)
    _require_scope(request)
    # Explicit observations are a rigorous lower bound on the compiled grid.
    # Reject a certainly oversized book before allocating the path-ID axis.
    _require_budget(request, request.scenario.observation_dates, max_raw_cube_bytes)
    path_source = _path_source(request)
    if path_source != previous.path_source_digest:
        raise SameGridIncompatible("native path source market, model, spots, settings or observations changed")
    if projected_today_fixing_changed(request, previous):
        raise SameGridIncompatible("projected today fixing edits require full native valuation")
    economics = economic_receipts(request, previous)
    if economics == {tid:source.economics for tid,source in previous.mark_sources.items()}:
        return _update_historical_fixings(previous, request, economics, path_source, max_raw_cube_bytes)
    prepared, book, forwards = prepare_cross_currency_source(request)
    _require_runtime(previous.runtime_identity)
    compiled = tuple(trade.trade_id for trade in request.portfolio.trades if isinstance(trade, Swap))
    _require_budget(request, prepared.grid.calendar_dates, max_raw_cube_bytes, geometry_compiled_trade_ids=compiled)
    return _evaluate(request, prepared, book, forwards, runtime_identity=previous.runtime_identity,
                     path_source_digest=path_source, economics=economics, previous=previous,
                     geometry_compiled_trade_ids=compiled)


__all__ = ["SameGridIncompatible", "SameGridMarkGeneration", "TradeMarkSource",
           "prepare_same_grid_trade_marks", "update_same_grid_trade_marks"]
