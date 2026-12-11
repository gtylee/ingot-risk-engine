"""Deterministic lifecycle replay over exact synthetic or simulated observations."""
from __future__ import annotations

from datetime import date, datetime
from types import MappingProxyType
from typing import Iterable, Mapping

from ingot.capfloor import CapFloorContract, CapFloorOptionlet
from ingot.domain import CashflowSpec, FXForward, FXSwap
from ingot.lifecycle.fixings import initial_fixings, lock_fixing, update_projections
from ingot.lifecycle.types import (
    AsOfPaymentTreatment,
    CashflowId,
    EventKind,
    FixingKey,
    FixingRecord,
    FixingStatus,
    LifecycleError,
    LifecyclePlan,
    LifecycleState,
    ExerciseSettlementObligation,
    MissingFixingError,
    OffGridEventError,
    PaidCashflow,
    PathObservation,
    UnsupportedLifecycleError,
)
from ingot.scenario_identity import ScenarioIdentity


def _cashflow_schedule(plan: LifecyclePlan) -> dict[CashflowId, tuple[date, str, str, object]]:
    schedule: dict[CashflowId, tuple[date, str, str, object]] = {}
    trade_by_id = {trade.trade_id: trade for trade in plan.trades}
    for spec in plan.cashflows:
        cashflow_id = CashflowId(spec.trade_id, spec.leg_no, spec.cashflow_no)
        schedule[cashflow_id] = (spec.pay_date, spec.currency,
                                 trade_by_id[spec.trade_id].netting_set, spec)
    for contract in plan.capfloor_contracts:
        assert isinstance(contract, CapFloorContract)
        for number, row in enumerate(contract.optionlets, start=1):
            schedule[CashflowId(contract.trade_id, 0, number)] = (
                row.pay_date, contract.currency, trade_by_id[contract.trade_id].netting_set,
                (contract, row))
    for trade in plan.trades:
        if isinstance(trade, FXForward):
            settlement_date = plan.fx_settlement_dates[trade.trade_id]
            bought_currency = trade.settlement_currency if trade.settlement == "Cash" else trade.bought_currency
            sold_currency = trade.settlement_currency if trade.settlement == "Cash" else trade.sold_currency
            schedule[CashflowId(trade.trade_id, 0, 0)] = (
                settlement_date, bought_currency, trade.netting_set, (trade, 0))
            schedule[CashflowId(trade.trade_id, 1, 0)] = (
                settlement_date, sold_currency, trade.netting_set, (trade, 1))
        elif isinstance(trade, FXSwap):
            schedule[CashflowId(trade.trade_id, 0, 0)] = (
                trade.near_date, trade.near_bought_currency, trade.netting_set, (trade, 0))
            schedule[CashflowId(trade.trade_id, 1, 0)] = (
                trade.near_date, trade.near_sold_currency, trade.netting_set, (trade, 1))
            schedule[CashflowId(trade.trade_id, 2, 0)] = (
                trade.far_date, trade.near_sold_currency, trade.netting_set, (trade, 2))
            schedule[CashflowId(trade.trade_id, 3, 0)] = (
                trade.far_date, trade.near_bought_currency, trade.netting_set, (trade, 3))
    for obligation in plan.exercise_settlements:
        schedule[obligation.cashflow_id] = (
            obligation.payment_date, obligation.currency, obligation.netting_set, obligation)
    if len(schedule) != (len(plan.cashflows)
                         + sum(len(contract.optionlets) for contract in plan.capfloor_contracts)
                         + 2 * sum(isinstance(trade, FXForward) for trade in plan.trades)
                         + 4 * sum(isinstance(trade, FXSwap) for trade in plan.trades)
                         + len(plan.exercise_settlements)):
        raise LifecycleError("duplicate cashflow IDs in compiled lifecycle plan")
    return schedule


def _fixing_record(records: Mapping[FixingKey, FixingRecord], key: FixingKey,
                   cashflow_id: CashflowId) -> FixingRecord:
    record = records.get(key)
    if record is None:
        raise MissingFixingError(
            f"missing fixing {key.index} for {key.fixing_date.isoformat()} at payment "
            f"{cashflow_id.trade_id}/{cashflow_id.leg_no}/{cashflow_id.cashflow_no}")
    if record.status == FixingStatus.PROJECTED:
        raise MissingFixingError(
            f"fixing {key.index} for {key.fixing_date.isoformat()} was not locked before payment")
    return record


def _signed_amount(cashflow_id: CashflowId, terms: object,
                   fixings: Mapping[FixingKey, FixingRecord]) -> float:
    if isinstance(terms, CashflowSpec):
        if terms.fixed_rate is not None:
            rate = terms.fixed_rate
        else:
            assert terms.index is not None and terms.fixing_date is not None
            record = _fixing_record(fixings, FixingKey(terms.index, terms.fixing_date), cashflow_id)
            rate = record.value
        amount = terms.notional * terms.accrual * (rate + terms.spread)
        return -amount if terms.payer else amount
    if isinstance(terms, tuple) and len(terms) == 2 and isinstance(terms[0], CapFloorContract):
        contract, row = terms
        assert isinstance(row, CapFloorOptionlet)
        record = _fixing_record(fixings, FixingKey(contract.index, row.fixing_date), cashflow_id)
        strike = (row.strike - row.spread) / row.gearing
        is_call = contract.option_type == "cap" if row.gearing > 0 else contract.option_type != "cap"
        option_rate = abs(row.gearing) * (
            max(record.value - strike, 0.0) if is_call
            else max(strike - record.value, 0.0))
        return contract.position * row.notional * row.coupon_accrual * option_rate
    if isinstance(terms, tuple) and len(terms) == 2 and isinstance(terms[0], FXForward):
        trade, leg_no = terms
        if trade.settlement == "Cash":
            key = FixingKey(trade.fixing_index, trade.fixing_date)
            rate = _fixing_record(fixings, key, cashflow_id).value
            if rate <= 0:
                raise LifecycleError(f"FX fixing {key.index} must be positive")
            pair = key.index.split("-")[-2:]
            if len(pair) != 2 or set(pair) != {trade.bought_currency, trade.sold_currency}:
                raise LifecycleError(
                    f"FX fixing {key.index} does not match contractual pair "
                    f"{trade.bought_currency}/{trade.sold_currency}"
                )
            bought_to_sold = rate if pair == [trade.bought_currency, trade.sold_currency] else 1.0 / rate
            if trade.settlement_currency == trade.bought_currency:
                return trade.bought_amount if leg_no == 0 else -trade.sold_amount / bought_to_sold
            return trade.bought_amount * bought_to_sold if leg_no == 0 else -trade.sold_amount
        return trade.bought_amount if leg_no == 0 else -trade.sold_amount
    if isinstance(terms, ExerciseSettlementObligation):
        return terms.signed_amount
    if isinstance(terms, tuple) and len(terms) == 2 and isinstance(terms[0], FXSwap):
        trade, leg_no = terms
        return (trade.near_bought_amount, -trade.near_sold_amount,
                trade.far_bought_amount, -trade.far_sold_amount)[leg_no]
    raise UnsupportedLifecycleError(f"unsupported cashflow terms for {cashflow_id}")


def initial_state(plan: LifecyclePlan, identity: ScenarioIdentity,
                  path_id: int | str) -> LifecycleState:
    """Create an opening path state with historical and as-of-settled flows."""
    if not isinstance(plan, LifecyclePlan):
        raise TypeError("plan must be a LifecyclePlan")
    if not isinstance(identity, ScenarioIdentity):
        raise TypeError("identity must be a ScenarioIdentity")
    if identity.clock_reference_date != plan.asof:
        raise LifecycleError("ScenarioIdentity clock reference date must equal plan asof")
    if (isinstance(path_id, bool) or not isinstance(path_id, (int, str))
            or not any(type(path_id) is type(value) and path_id == value
                       for value in identity.path_ids)):
        raise LifecycleError(f"path_id {path_id!r} is not present in ScenarioIdentity")

    schedule = _cashflow_schedule(plan)
    fixing_records = dict(initial_fixings(plan))
    processed: set[str] = set()
    if plan.asof_payment_treatment == AsOfPaymentTreatment.SETTLED:
        for event in plan.events:
            if event.event_date != plan.asof or event.kind != EventKind.FIXING:
                continue
            key = event.fixing_key
            assert key is not None
            previous = fixing_records.get(key)
            if previous is not None and previous.status in {FixingStatus.HISTORICAL, FixingStatus.LOCKED}:
                continue
            if (previous is not None and previous.status == FixingStatus.PROJECTED
                    and plan.missing_today_fixing.value == "project"):
                fixing_records[key] = lock_fixing(
                    previous.value, plan.asof, source="explicit asof projection")
                continue
            raise MissingFixingError(
                f"asof-settled opening requires fixing {key.index} for {key.fixing_date.isoformat()}")
        processed.update(event.event_id for event in plan.events if event.event_date == plan.asof)
    remaining: list[CashflowId] = []
    paid: list[PaidCashflow] = []
    for cashflow_id, (pay_date, currency, netting_set, terms) in schedule.items():
        settled_at_open = (pay_date == plan.asof
                           and plan.asof_payment_treatment == AsOfPaymentTreatment.SETTLED)
        if pay_date < plan.asof or settled_at_open:
            amount = _signed_amount(cashflow_id, terms, fixing_records)
            paid.append(PaidCashflow(cashflow_id, identity, path_id, netting_set,
                                     pay_date, currency, amount))
        else:
            remaining.append(cashflow_id)
    remaining.sort(key=lambda value: (schedule[value][0], value))
    paid.sort(key=lambda entry: (entry.payment_date, entry.cashflow_id))
    return LifecycleState(
        plan.asof, plan.asof, identity, path_id, plan.semantic_digest, fixing_records,
        tuple(remaining), tuple(paid), frozenset(processed))


def reset_state(plan: LifecyclePlan, identity: ScenarioIdentity,
                path_id: int | str) -> LifecycleState:
    """Reset one path to its as-of history, discarding all replayed events."""
    return initial_state(plan, identity, path_id)


def _process_fixing(plan: LifecyclePlan, event, observation: PathObservation,
                    records: dict[FixingKey, FixingRecord]) -> None:
    key = event.fixing_key
    assert key is not None
    previous = records.get(key)
    if previous is not None and previous.status in {FixingStatus.HISTORICAL, FixingStatus.LOCKED}:
        return
    actual = observation.fixings.get(key)
    if actual is not None:
        records[key] = lock_fixing(actual, observation.observation_date)
        return
    if key.fixing_date == plan.asof and plan.missing_today_fixing.value == "project":
        projected = records.get(key)
        if projected is not None and projected.status == FixingStatus.PROJECTED:
            records[key] = lock_fixing(projected.value, observation.observation_date,
                                       source="explicit asof projection")
            return
    raise MissingFixingError(
        f"missing fixing observation {key.index} for {key.fixing_date.isoformat()}")


def advance(plan: LifecyclePlan, state: LifecycleState,
            observation: PathObservation) -> LifecycleState:
    """Apply one exact observation date, processing its events once in phase order."""
    if state.asof != plan.asof:
        raise LifecycleError("state and plan asof dates differ")
    if state.plan_digest != plan.semantic_digest:
        raise LifecycleError("lifecycle state semantic plan digest does not match the supplied plan")
    if not isinstance(observation, PathObservation):
        raise TypeError("observation must be a PathObservation")
    current = observation.observation_date
    if current not in plan.observation_dates:
        raise OffGridEventError(f"observation on {current.isoformat()} is off the lifecycle grid")
    if not state.started and current != plan.asof:
        raise OffGridEventError("the first lifecycle observation must be exactly on asof")
    if state.started and current <= state.current_date:
        raise LifecycleError("path observation dates must advance strictly")
    if current < state.current_date:
        raise LifecycleError("path replay cannot move backwards")

    crossed = [event for event in plan.events
               if state.current_date < event.event_date < current
               and event.event_id not in state.processed_event_ids]
    if crossed:
        first = min(crossed, key=lambda event: (event.event_date, event.event_id))
        raise OffGridEventError(
            f"replay skipped exact lifecycle event {first.event_id} on {first.event_date.isoformat()}")

    records = dict(update_projections(state.fixings, observation.projected_fixings, current))
    remaining = set(state.remaining_cashflow_ids)
    paid = list(state.paid_ledger)
    processed = set(state.processed_event_ids)
    schedule = _cashflow_schedule(plan)
    events_today = [event for event in plan.events
                    if event.event_date == current and event.event_id not in processed]
    for event in events_today:
        if event.kind == EventKind.FIXING:
            _process_fixing(plan, event, observation, records)
        elif event.kind in {EventKind.PAYMENT, EventKind.SETTLEMENT}:
            for cashflow_id in event.cashflow_ids:
                if cashflow_id not in remaining:
                    continue
                pay_date, currency, netting_set, terms = schedule[cashflow_id]
                amount = _signed_amount(cashflow_id, terms, records)
                paid.append(PaidCashflow(cashflow_id, state.identity, state.path_id,
                                         netting_set, pay_date, currency, amount))
                remaining.remove(cashflow_id)
        processed.add(event.event_id)

    remaining_ordered = tuple(sorted(remaining, key=lambda value: (schedule[value][0], value)))
    return LifecycleState(
        plan.asof, current, state.identity, state.path_id, plan.semantic_digest,
        MappingProxyType(records),
        remaining_ordered, tuple(paid), frozenset(processed), True)


def aggregate_paid_ledger(
    state: LifecycleState,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
) -> Mapping[tuple[ScenarioIdentity, int | str, str, date, str], float]:
    """Aggregate signed paid flows by path, netting set, date, and currency.

    Supplying both boundaries selects the MPOR interval ``(start_date, end_date]``.
    """
    for value, name in ((start_date, "start_date"), (end_date, "end_date")):
        if value is not None and (isinstance(value, datetime) or not isinstance(value, date)):
            raise ValueError(f"{name} must be a calendar date")
    if start_date is not None and end_date is not None and end_date < start_date:
        raise ValueError("end_date must not precede start_date")
    totals: dict[tuple[ScenarioIdentity, int | str, str, date, str], float] = {}
    for row in state.paid_ledger:
        if start_date is not None and row.payment_date <= start_date:
            continue
        if end_date is not None and row.payment_date > end_date:
            continue
        key = (row.identity, row.path_id, row.netting_set, row.payment_date, row.currency)
        totals[key] = totals.get(key, 0.0) + row.signed_amount
    return MappingProxyType(totals)


def replay_path(plan: LifecyclePlan, identity: ScenarioIdentity, path_id: int | str,
                observations: Iterable[PathObservation]) -> LifecycleState:
    """Replay observations from asof and return the final path-isolated state."""
    values = tuple(observations)
    state = initial_state(plan, identity, path_id)
    for observation in values:
        state = advance(plan, state, observation)
    return state


__all__ = ["advance", "aggregate_paid_ledger", "initial_state", "replay_path", "reset_state"]
