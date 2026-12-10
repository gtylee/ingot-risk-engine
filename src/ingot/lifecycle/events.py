"""Compile exact lifecycle events from INGOT's existing trade contracts."""
from __future__ import annotations

from datetime import date, datetime
from functools import lru_cache
from math import isfinite
from pathlib import Path
from typing import Iterable, Mapping

from ingot.capfloor import CapFloorContract
from ingot.domain import (CapFloorTrade, CashflowSpec, FXForward, FXSwap, RunRequest,
                          Swap, Trade, ValuationContext)
from ingot.market import compile_capfloor_contracts, compile_cashflow_specs
from ingot.market.ql_conventions import _fx_adjusted_value_date
from ingot.lifecycle.types import (
    CashflowId,
    AsOfPaymentTreatment,
    EventKind,
    FixingKey,
    FixingRequirement,
    LifecycleError,
    LifecycleEvent,
    LifecyclePlan,
    ExerciseSettlementObligation,
    MissingFixingError,
    MissingTodayFixing,
    OffGridEventError,
    OffGridPolicy,
    UnsupportedLifecycleError,
)


def _date(value: date, field: str) -> None:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise ValueError(f"{field} must be a calendar date")


def _normalize_fixings(values: Mapping[FixingKey | tuple[str, date], float] | None,
                       field: str) -> dict[FixingKey, float]:
    result: dict[FixingKey, float] = {}
    for raw_key, value in (values or {}).items():
        key = raw_key if isinstance(raw_key, FixingKey) else FixingKey(*raw_key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{field} values must be finite numbers")
        if not isfinite(value):
            raise ValueError(f"{field} values must be finite numbers")
        if key in result:
            raise ValueError(f"duplicate {field} for {key.index} on {key.fixing_date}")
        result[key] = float(value)
    return result


@lru_cache(maxsize=128)
def _compile_contracts(
    trades: tuple[Trade, ...],
    context: ValuationContext | None,
) -> tuple[tuple[CashflowSpec, ...], tuple[CapFloorContract, ...]]:
    """Cache schedule compilation by immutable trade and convention content."""
    capfloor_trades = tuple(trade for trade in trades if isinstance(trade, CapFloorTrade))
    if not any(isinstance(trade, Swap) for trade in trades) and not capfloor_trades:
        return (), ()
    if context is None:
        raise UnsupportedLifecycleError(
            "mixed-currency schedule compilation requires an explicit RunRequest context"
        )
    request = RunRequest(context, trades, Path("."), Path("."), Path("."), None,
                         Path("."), Path("."), Path("."), "lifecycle", {})
    cashflows = compile_cashflow_specs(request)
    capfloors = compile_capfloor_contracts(
        context, capfloor_trades)
    return cashflows, capfloors


def _source_contract_context(trades: tuple[Trade, ...], asof: date) -> ValuationContext | None:
    """Infer a schedule-only context from one unambiguous contract currency."""
    currencies = {
        leg.currency
        for trade in trades if isinstance(trade, Swap)
        for leg in trade.legs
    }
    currencies.update(
        trade.currency for trade in trades if isinstance(trade, CapFloorTrade)
    )
    if len(currencies) != 1:
        return None
    return ValuationContext(asof, next(iter(currencies)))


def compile_lifecycle(
    trades: Iterable[Trade],
    asof: date,
    *,
    historical_fixings: Mapping[FixingKey | tuple[str, date], float] | None = None,
    projected_fixings: Mapping[FixingKey | tuple[str, date], float] | None = None,
    fx_settlement_dates: Mapping[str, date] | None = None,
    request: RunRequest | None = None,
    missing_today_fixing: MissingTodayFixing | str = MissingTodayFixing.REQUIRE,
    observation_dates: Iterable[date] | None = None,
    off_grid_policy: OffGridPolicy | str = OffGridPolicy.REJECT,
    asof_payment_treatment: AsOfPaymentTreatment | str = AsOfPaymentTreatment.SETTLED,
    exercise_settlements: Iterable[ExerciseSettlementObligation] = (),
) -> LifecyclePlan:
    """Compile event dates and fixing requirements without repricing the market.

    ``observation_dates`` is an explicit scenario grid. Event dates outside it
    fail under ``reject`` or are inserted into the returned grid under the
    explicitly selected ``insert`` policy. No date interpolation is performed.
    FX forwards require ``request`` or an explicit, already-resolved
    ``fx_settlement_dates`` map. Schedule compilation uses the request context
    when supplied, or the unique source contract currency; mixed-currency
    schedules without a request context fail closed. As-of payments default to
    settled at opening.
    """
    _date(asof, "asof")
    trade_tuple = tuple(trades)
    if any(not isinstance(trade, (Swap, FXForward, FXSwap, CapFloorTrade)) for trade in trade_tuple):
        raise UnsupportedLifecycleError("only Swap, FXForward, FXSwap and CapFloorTrade lifecycle events are supported")
    ids = [trade.trade_id for trade in trade_tuple]
    if len(ids) != len(set(ids)):
        raise LifecycleError("trade_id values must be unique in a lifecycle plan")
    try:
        today_policy = MissingTodayFixing(missing_today_fixing)
        grid_policy = OffGridPolicy(off_grid_policy)
        payment_treatment = AsOfPaymentTreatment(asof_payment_treatment)
    except ValueError as exc:
        raise ValueError("invalid missing-today, off-grid, or as-of payment policy") from exc

    history = _normalize_fixings(historical_fixings, "historical fixing")
    projections = _normalize_fixings(projected_fixings, "projected fixing")
    if any(key.fixing_date > asof for key in history):
        raise ValueError("historical_fixings cannot contain dates after asof")
    if any(key.fixing_date < asof for key in projections):
        raise ValueError("projected_fixings cannot contain dates before asof")

    settlement_dates = dict(fx_settlement_dates or {})
    for trade_id, settlement_date in settlement_dates.items():
        _date(settlement_date, f"fx_settlement_dates[{trade_id!r}]")
    fx_components = tuple(
        component for trade in trade_tuple
        for component in (trade.components() if isinstance(trade, FXSwap) else
                          (trade,) if isinstance(trade, FXForward) else ())
    )
    fx_trade_ids = {trade.trade_id for trade in fx_components}
    if request is not None:
        if request.context.asof != asof or request.portfolio != trade_tuple:
            raise ValueError("request context and portfolio must match lifecycle asof and trades")
        resolved = {trade.trade_id: _fx_adjusted_value_date(request, trade)
                    for trade in fx_components}
        if settlement_dates and settlement_dates != resolved:
            raise ValueError("explicit FX settlement dates disagree with convention-resolved value dates")
        settlement_dates = resolved
        contract_context = request.context
    else:
        contract_context = _source_contract_context(trade_tuple, asof)
    missing_settlements = fx_trade_ids - settlement_dates.keys()
    extra_settlements = settlement_dates.keys() - fx_trade_ids
    if missing_settlements:
        raise UnsupportedLifecycleError(
            "FX lifecycle requires an explicitly resolved convention-adjusted settlement date for "
            + ", ".join(sorted(missing_settlements)))
    if extra_settlements:
        raise ValueError("fx_settlement_dates contains unknown or non-FX trade IDs")

    cashflows, capfloors = _compile_contracts(trade_tuple, contract_context)
    exercise_settlement_tuple = tuple(exercise_settlements)
    if any(not isinstance(item, ExerciseSettlementObligation) for item in exercise_settlement_tuple):
        raise ValueError("exercise_settlements must contain ExerciseSettlementObligation values")
    scheduled_ids = {
        CashflowId(spec.trade_id, spec.leg_no, spec.cashflow_no) for spec in cashflows
    }
    scheduled_ids.update(
        CashflowId(contract.trade_id, 0, number)
        for contract in capfloors for number, _ in enumerate(contract.optionlets, start=1)
    )
    scheduled_ids.update(
        CashflowId(trade.trade_id, leg_no, 0)
        for trade in trade_tuple if isinstance(trade, FXForward) for leg_no in (0, 1)
    )
    if scheduled_ids.intersection(item.cashflow_id for item in exercise_settlement_tuple):
        raise ValueError("exercise settlement cashflow IDs collide with scheduled trade cashflows")
    events: list[LifecycleEvent] = []
    requirements: list[FixingRequirement] = []
    requirements_by_key: dict[FixingKey, list[CashflowId]] = {}

    for spec in cashflows:
        cashflow_id = CashflowId(spec.trade_id, spec.leg_no, spec.cashflow_no)
        events.append(LifecycleEvent(
            f"PAYMENT|{spec.trade_id}|{spec.leg_no}|{spec.cashflow_no}", spec.pay_date,
            EventKind.PAYMENT, spec.trade_id, (cashflow_id,)))
        if spec.index is not None:
            assert spec.fixing_date is not None
            key = FixingKey(spec.index, spec.fixing_date)
            requirements.append(FixingRequirement(key, cashflow_id))
            requirements_by_key.setdefault(key, []).append(cashflow_id)

    trade_by_id = {trade.trade_id: trade for trade in trade_tuple}
    for contract in capfloors:
        trade = trade_by_id[contract.trade_id]
        assert isinstance(trade, CapFloorTrade)
        events.append(LifecycleEvent(
            f"EXPIRY|{trade.trade_id}", trade.end, EventKind.EXPIRY, trade.trade_id))
        for number, row in enumerate(contract.optionlets, start=1):
            cashflow_id = CashflowId(contract.trade_id, 0, number)
            key = FixingKey(contract.index, row.fixing_date)
            requirements.append(FixingRequirement(key, cashflow_id))
            requirements_by_key.setdefault(key, []).append(cashflow_id)
            events.append(LifecycleEvent(
                f"PAYMENT|{cashflow_id.trade_id}|{cashflow_id.leg_no}|{cashflow_id.cashflow_no}",
                row.pay_date, EventKind.PAYMENT, contract.trade_id, (cashflow_id,)))

    for obligation in exercise_settlement_tuple:
        cashflow_id = obligation.cashflow_id
        events.append(LifecycleEvent(
            f"PAYMENT|{cashflow_id.trade_id}|{cashflow_id.leg_no}|{cashflow_id.cashflow_no}",
            obligation.payment_date, EventKind.PAYMENT, cashflow_id.trade_id, (cashflow_id,)))

    for trade in trade_tuple:
        if isinstance(trade, FXForward):
            bought_id = CashflowId(trade.trade_id, 0, 0)
            sold_id = CashflowId(trade.trade_id, 1, 0)
            events.append(LifecycleEvent(
                f"MATURITY|{trade.trade_id}", trade.maturity, EventKind.MATURITY, trade.trade_id))
            if trade.settlement == "Cash":
                key = FixingKey(trade.fixing_index, trade.fixing_date)
                requirements.append(FixingRequirement(key, bought_id))
                requirements_by_key.setdefault(key, []).append(bought_id)
            events.append(LifecycleEvent(
                f"SETTLEMENT|{trade.trade_id}", settlement_dates[trade.trade_id], EventKind.SETTLEMENT,
                trade.trade_id, (bought_id, sold_id)))
        elif isinstance(trade, FXSwap):
            ids = tuple(CashflowId(trade.trade_id, leg_no, 0) for leg_no in range(4))
            events.append(LifecycleEvent(
                f"MATURITY|{trade.trade_id}", trade.far_date,
                EventKind.MATURITY, trade.trade_id))
            events.append(LifecycleEvent(
                f"SETTLEMENT|{trade.trade_id}.near", trade.near_date,
                EventKind.SETTLEMENT, trade.trade_id, ids[:2]))
            events.append(LifecycleEvent(
                f"SETTLEMENT|{trade.trade_id}.far", trade.far_date,
                EventKind.SETTLEMENT, trade.trade_id, ids[2:]))

    for key, linked_ids in requirements_by_key.items():
        events.append(LifecycleEvent(
            f"FIXING|{key.index}|{key.fixing_date:%Y%m%d}", key.fixing_date,
            EventKind.FIXING, linked_ids[0].trade_id, tuple(sorted(set(linked_ids))), key))

    # Historical fixings must be present even when their associated coupons
    # have already paid; initial paid ledger amounts are reconstructed from them.
    required_history = {r.key for r in requirements if r.key.fixing_date < asof}
    missing_history = sorted(required_history - history.keys())
    if missing_history:
        key = missing_history[0]
        raise MissingFixingError(
            f"missing historical fixing {key.index} for {key.fixing_date.isoformat()}")
    today_keys = {r.key for r in requirements if r.key.fixing_date == asof}
    missing_today = sorted(today_keys - history.keys())
    if missing_today and today_policy == MissingTodayFixing.REQUIRE:
        key = missing_today[0]
        raise MissingFixingError(
            f"missing asof fixing {key.index} for {key.fixing_date.isoformat()}; "
            "select missing_today_fixing='project' to allow an explicit projection")
    if today_policy == MissingTodayFixing.PROJECT and payment_treatment == AsOfPaymentTreatment.SETTLED:
        missing_opening = sorted(today_keys - history.keys() - projections.keys())
        if missing_opening:
            key = missing_opening[0]
            raise MissingFixingError(
                f"asof-settled opening requires a historical or projected fixing for "
                f"{key.index} on {key.fixing_date.isoformat()}; use asof_payment_treatment='pending' "
                "to provide an actual same-day observation")

    # Keep historical events out of replay; their state is carried in fixing
    # history and the initial paid ledger instead.
    events = [event for event in events if event.event_date >= asof]
    phase = {EventKind.FIXING: 0, EventKind.EXPIRY: 1, EventKind.MATURITY: 2,
             EventKind.SETTLEMENT: 3, EventKind.PAYMENT: 4}
    events.sort(key=lambda e: (e.event_date, phase[e.kind], e.event_id))
    requirements.sort(key=lambda r: (r.key.fixing_date, r.key.index, r.cashflow_id))

    event_dates = {event.event_date for event in events}
    if observation_dates is None:
        grid = tuple(sorted({asof, *event_dates}))
    else:
        supplied = tuple(observation_dates)
        for value in supplied:
            _date(value, "observation_dates item")
        if len(set(supplied)) != len(supplied):
            raise ValueError("observation_dates cannot contain duplicates")
        grid = tuple(sorted(supplied))
    if any(value < asof for value in grid):
        raise ValueError("observation_dates cannot precede asof")
    required_dates = event_dates | {asof}
    missing_grid_dates = required_dates - set(grid)
    if missing_grid_dates and grid_policy == OffGridPolicy.REJECT:
        first = min(missing_grid_dates)
        raise OffGridEventError(
            f"lifecycle event on {first.isoformat()} is off the observation grid")
    if missing_grid_dates:
        grid = tuple(sorted(set(grid) | required_dates))

    return LifecyclePlan(
        asof, trade_tuple, cashflows, tuple(capfloors), tuple(events), tuple(requirements),
        history, projections, settlement_dates, today_policy, grid_policy, payment_treatment, grid,
        exercise_settlement_tuple)


__all__ = ["compile_lifecycle"]
