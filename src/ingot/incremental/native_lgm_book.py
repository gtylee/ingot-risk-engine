"""Exact same-event-grid native LGM trade-mark generations.

Local fixed/indexed-term swaps and contract-date deliverable FX only. No
scenario market or QuantLib handle survives publication. Each live trade owns
one immutable float64 [date,path] mark; an amendment shares unaltered row
owners with the parent, not a parent generation or a history of deleted rows.
The session's retained-byte budget also counts public raw/deflated cubes.

Any changed model, curve source, factor, fixing convention, valuation settings
or exact event/role grid signals a complete native fallback. Actual historical
fixing values are coupon inputs, not Gaussian path inputs. Complete coupon
binding is performed before partial mark evaluation so an amended trade cannot
hide conflicting shared fixing geometry or a newly missing historical fixing.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date
from types import MappingProxyType
from typing import Mapping

from ingot.conventions.runtime import quantlib_runtime_identity
from ingot.domain.trades import Swap, FXForward
from ingot.errors import UnsupportedAnalyticsError
from ingot.exposure.array_storage import Float64Array
from ingot.exposure.native import validate_credit_coverage
from ingot.native_cross_currency import CrossCurrencyLgmRequest, prepare_cross_currency_source
from ingot.native_coupon_bindings import select_native_coupon_bindings
from ingot.native_scenarios import _bindings, _counterparty_assignments
from ingot.scenario_pricing.lgm_fx import price_lgm_fx_forward
from ingot.scenario_pricing.lgm_swap_paths import price_lgm_swap_path_marks
from ingot.simulation.paths import ScenarioPaths

from .audit import source_identity


class SameGridIncompatible(UnsupportedAnalyticsError):
    """Legitimate incompatibility: evaluate the full native request instead."""

    def __init__(self, message: str, *, geometry_compiled_trade_ids: tuple[str, ...] = ()):
        super().__init__(message)
        self.geometry_compiled_trade_ids = tuple(geometry_compiled_trade_ids)


@dataclass(frozen=True, slots=True)
class TradeMarkSource:
    """Exact contractual economics and actually consumed historical fixing values."""

    economics: str
    fixing_values: tuple[tuple[str, date, float], ...]
    resolved_coupon_source: str | None


@dataclass(frozen=True, slots=True, init=False)
class SameGridMarkGeneration:
    """Trusted producer-owned current request, paths and immutable trade marks."""

    request: CrossCurrencyLgmRequest = field(repr=False)
    paths: ScenarioPaths = field(repr=False)
    marks: Mapping[str, Float64Array] = field(repr=False)
    mark_sources: Mapping[str, TradeMarkSource] = field(repr=False)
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


def _economics(trade):
    # Counterparty/netting assignment affects aggregation, not signed marks.
    if isinstance(trade, Swap):
        terms = ("Swap", trade.legs)
    else:
        terms = ("FXForward", trade.maturity, trade.bought_currency, trade.bought_amount,
                 trade.sold_currency, trade.sold_amount)
    return source_identity(terms)


def _group_by_trade(values):
    result = {}
    for key, value in values.items():
        result.setdefault(key[0], []).append((key, value))
    return result


def _mark_sources(request, bindings, economics):
    trade_flows = {}
    if bindings is not None:
        for flow in bindings.cashflows:
            trade_flows.setdefault(flow.trade_id, []).append(flow)
        leg_days = _group_by_trade(bindings.fixing_days_by_leg)
        periods = _group_by_trade(bindings.index_periods)
        backfills = _group_by_trade(bindings.index_backfills)
    sources = {}
    asof = request.context.asof
    for trade in request.portfolio.trades:
        tid = trade.trade_id
        if isinstance(trade, FXForward):
            sources[tid] = TradeMarkSource(economics[tid], (), None)
            continue
        flows = tuple(trade_flows[tid])
        fixing_keys = sorted({(flow.index, flow.fixing_date) for flow in flows
                              if flow.index is not None and flow.pay_date > asof
                              and flow.fixing_date <= asof})
        fixings = tuple((name, day, bindings.observed_fixings[(name, day)]) for name,day in fixing_keys)
        # Hash actual native terms and binder output, not inferred cashflow
        # dates or an estimated schedule. Periods/backfills are source-bound.
        resolved = source_identity((
            flows, tuple(leg_days.get(tid, ())), tuple(periods.get(tid, ())),
            tuple(backfills.get(tid, ())), fixings, bindings.asof_fixing_treatment.value,
        ))
        sources[tid] = TradeMarkSource(economics[tid], fixings, resolved)
    return sources


def _require_runtime(expected):
    if quantlib_runtime_identity() != expected:
        raise ValueError("QuantLib runtime changed since same-grid marks; reopen from a stable runtime")


def _publish(request, paths, marks, sources, *, path_source_digest, runtime_identity,
             previous, repriced, geometry_compiled_trade_ids):
    ids = tuple(trade.trade_id for trade in request.portfolio.trades)
    shape = (len(paths.grid.calendar_dates), len(paths.path_ids))
    if (set(marks) != set(ids) or set(sources) != set(ids)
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
    request_digest = source_identity(request)
    _require_runtime(runtime_identity)
    result = object.__new__(SameGridMarkGeneration)
    for name, value in (
            ("request", request), ("paths", paths),
            ("marks", MappingProxyType({tid:marks[tid] for tid in ids})),
            ("mark_sources", MappingProxyType({tid:sources[tid] for tid in ids})),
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
            or tuple(previous.mark_sources) != tuple(previous.marks)):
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
    sources = _mark_sources(request, bindings, economics)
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
    return _publish(request, market.paths, marks, sources, path_source_digest=path_source_digest,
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
    economics = {trade.trade_id:_economics(trade) for trade in request.portfolio.trades}
    prepared, book, forwards = prepare_cross_currency_source(request)
    _require_runtime(runtime)
    compiled = tuple(trade.trade_id for trade in request.portfolio.trades if isinstance(trade, Swap))
    _require_budget(request, prepared.grid.calendar_dates, max_raw_cube_bytes, geometry_compiled_trade_ids=compiled)
    return _evaluate(request, prepared, book, forwards, runtime_identity=runtime,
                     path_source_digest=path_source, economics=economics, previous=None,
                     geometry_compiled_trade_ids=compiled)


def update_same_grid_trade_marks(previous: SameGridMarkGeneration, request: CrossCurrencyLgmRequest, *,
                                 max_raw_cube_bytes: int | None = None) -> SameGridMarkGeneration:
    """Reuse exact paths and unchanged raw mark owners, or explicitly require cold.

    No path reuse is inferred from the seed. Complete new geometry is compiled
    for amendments/additions/deletions. Pure credit/assignment/reordering/PFE
    edits prove unchanged trade economics and fixings directly, so they need
    no geometry work at all. Failed candidates cannot mutate the parent.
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
    economics = {trade.trade_id:_economics(trade) for trade in request.portfolio.trades}
    if (economics == {tid:source.economics for tid,source in previous.mark_sources.items()}
            and source_identity(request.market.fixings) == source_identity(previous.request.market.fixings)):
        # No event owners or geometry changed; exact same paths/mark objects.
        _require_budget(request, previous.paths.grid.calendar_dates, max_raw_cube_bytes)
        return _publish(request, previous.paths, previous.marks, previous.mark_sources,
                        path_source_digest=path_source, runtime_identity=previous.runtime_identity,
                        previous=previous, repriced=set(), geometry_compiled_trade_ids=())
    prepared, book, forwards = prepare_cross_currency_source(request)
    _require_runtime(previous.runtime_identity)
    compiled = tuple(trade.trade_id for trade in request.portfolio.trades if isinstance(trade, Swap))
    _require_budget(request, prepared.grid.calendar_dates, max_raw_cube_bytes, geometry_compiled_trade_ids=compiled)
    return _evaluate(request, prepared, book, forwards, runtime_identity=previous.runtime_identity,
                     path_source_digest=path_source, economics=economics, previous=previous,
                     geometry_compiled_trade_ids=compiled)


__all__ = ["SameGridIncompatible", "SameGridMarkGeneration", "TradeMarkSource",
           "prepare_same_grid_trade_marks", "update_same_grid_trade_marks"]
