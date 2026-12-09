"""Immutable per-trade native mark dependencies and historical fixing receipts.

These receipts describe actual compiled/bound coupon economics, not a guessed
calendar or a fixing date inferred from the trade start. They contain no live
QuantLib handles. All marks consuming the same index/date are invalidated.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from ingot.domain.trades import Swap, FXForward

from .audit import source_identity


@dataclass(frozen=True, slots=True)
class TradeMarkSource:
    """Actual economics, dated geometry and consumed historical fixing values."""

    economics: str
    fixing_values: tuple[tuple[str, date, float], ...]
    resolved_coupon_source: str | None
    geometry_identity: str | None


def _economics(trade):
    # Counterparty/netting assignment affects aggregation, not signed marks.
    if isinstance(trade, Swap):
        terms = ("Swap", trade.legs)
    else:
        terms = ("FXForward", trade.maturity, trade.bought_currency, trade.bought_amount,
                 trade.sold_currency, trade.sold_amount)
    return source_identity(terms)


def economic_receipts(request, previous=None):
    """Same immutable trade object implies exactly the same economics digest."""
    originals = ({trade.trade_id: trade for trade in previous.request.portfolio.trades}
                 if previous is not None else {})
    return {trade.trade_id: (previous.mark_sources[trade.trade_id].economics
                            if originals.get(trade.trade_id) is trade else _economics(trade))
            for trade in request.portfolio.trades}


def group_cashflows(flows):
    grouped = {}
    for flow in flows:
        grouped.setdefault(flow.trade_id, []).append(flow)
    return {tid: tuple(rows) for tid, rows in grouped.items()}


def _group_by_trade(values):
    result = {}
    for key, value in values.items():
        result.setdefault(key[0], []).append((key, value))
    return result


def mark_sources(trades, asof, bindings, economics):
    """Read exact resolved fixing/period/backfill data from the native binder."""
    trade_flows = {}
    if bindings is not None:
        trade_flows = group_cashflows(bindings.cashflows)
        leg_days = _group_by_trade(bindings.fixing_days_by_leg)
        periods = _group_by_trade(bindings.index_periods)
        backfills = _group_by_trade(bindings.index_backfills)
    sources = {}
    for trade in trades:
        tid = trade.trade_id
        if isinstance(trade, FXForward):
            sources[tid] = TradeMarkSource(economics[tid], (), None, None)
            continue
        flows = trade_flows[tid]
        fixing_keys = sorted({(flow.index, flow.fixing_date) for flow in flows
                              if flow.index is not None and flow.pay_date > asof
                              and flow.fixing_date <= asof})
        fixings = tuple((name, day, bindings.observed_fixings[(name, day)]) for name,day in fixing_keys)
        geometry = source_identity((
            flows, tuple(leg_days.get(tid, ())), tuple(periods.get(tid, ())),
            tuple(backfills.get(tid, ())), bindings.asof_fixing_treatment.value,
        ))
        # Exact source receipt includes fixing float representation (signed
        # zero is intentionally distinct, unlike ordinary float equality).
        resolved = source_identity((geometry, fixings))
        sources[tid] = TradeMarkSource(economics[tid], fixings, resolved, geometry)
    return sources


def changed_consumed_fixings(request, previous):
    """Only after proving unchanged economics/grid/settings/registry/runtime.

    Past fixings of settled coupons and unrelated observations are not read by
    the native mark binder. Projected *today* with a live term coupon remains
    outside this source family. Every consumed key was validated by the cold
    binder; deleting any of them is an invalid input, not a cache miss.
    """
    changed = []
    values = request.market.fixings
    for trade in request.portfolio.trades:
        tid = trade.trade_id
        dependency = previous.mark_sources[tid]
        affected = False
        for index, day, value in dependency.fixing_values:
            if day == request.context.asof and request.settings.today_fixing != "historical":
                raise ValueError("retained native fixing receipt has unsupported projected today observation")
            key = index, day
            if key not in values:
                raise ValueError(f"missing historical swap fixing: {key}")
            if values[key].hex() != value.hex():
                affected = True
        if affected:
            changed.append(tid)
    return tuple(changed)


def projected_today_fixing_changed(request, previous):
    """A same-day edit under projected-today policy is outside historical reuse."""
    if request.settings.today_fixing == "historical":
        return False
    current, old = request.market.fixings, previous.request.market.fixings
    for key in set(current) | set(old):
        if key[1] != request.context.asof:
            continue
        if key not in current or key not in old or current[key].hex() != old[key].hex():
            return True
    return False
