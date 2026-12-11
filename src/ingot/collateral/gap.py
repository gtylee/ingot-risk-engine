"""Explicit-factor accumulation of paid cashflows into each closeout gap."""
from __future__ import annotations

from hashlib import sha256

from .types import (CloseoutSchedule, GapCashflowAccumulationFactors,
                    GapCashflowPaths, MporCashFlowMode, PaidCashflowLedger)


def paid_cashflow_ledger_fingerprint(ledger: PaidCashflowLedger) -> str:
    """Content digest for the signed ledger that supplied an accumulated gap."""
    identity = ledger.identity
    payload = repr((
        ledger.ledger_id, ledger.netting_set, ledger.payment_ids,
        tuple(day.isoformat() for day in ledger.payment_dates),
        tuple(tuple(float(value).hex() for value in row) for row in ledger.amounts),
        ledger.currency, ledger.path_ids, identity.run_id, identity.base_currency,
        identity.measure_currency, identity.measure, identity.clock_reference_date.isoformat(),
        identity.day_counter, identity.path_ids,
    )).encode("utf-8")
    return sha256(payload).hexdigest()


def accumulate_gap_cashflows(
    ledger: PaidCashflowLedger,
    schedule: CloseoutSchedule,
    accumulation: GapCashflowAccumulationFactors,
    *,
    cashflow_mode: MporCashFlowMode | str = MporCashFlowMode.NONE_PAY,
    mpor_mode: str = "ActualDate",
) -> GapCashflowPaths:
    """Accumulate source-signed payments on `(default, closeout]`.

    No factor, numeraire ratio, payment schedule, or policy identifier is inferred.
    The caller supplies a factor for every [default, payment, path] cell; factors
    for payments outside an event's gap are ignored. ``NonePay`` includes both
    signs, ``WePay`` includes positive flows, ``TheyPay`` includes negative
    flows, and ``BothPay`` includes neither. ORE's ``StickyDate`` convention
    requires ``NonePay`` but carries those flows in the closeout mark itself;
    its separate gap is therefore zero to avoid counting the same payment twice.
    """
    try:
        mode = MporCashFlowMode(cashflow_mode).value
    except (TypeError, ValueError) as exc:
        raise ValueError("unsupported MPOR cashflow mode") from exc
    if mpor_mode not in {"ActualDate", "StickyDate"}:
        raise ValueError("MPOR mode must be ActualDate or StickyDate")
    if mpor_mode == "StickyDate" and mode != MporCashFlowMode.NONE_PAY.value:
        raise ValueError("StickyDate MPOR supports only NonePay")
    if accumulation.ledger_id != ledger.ledger_id:
        raise ValueError("accumulation factors must reference the originating payment ledger")
    if accumulation.payment_ids != ledger.payment_ids:
        raise ValueError("accumulation payment IDs must match the originating ledger order")
    if accumulation.identity != ledger.identity or accumulation.path_ids != ledger.path_ids:
        raise ValueError("payment ledger and accumulation factors must share scenario identity and path order")
    if accumulation.currency != ledger.currency:
        raise ValueError("payment ledger and accumulation factor currencies must match")
    if accumulation.default_dates != schedule.default_dates or accumulation.closeout_dates != schedule.closeout_dates:
        raise ValueError("accumulation factor axes must exactly match the closeout schedule")
    amounts = []
    included_by_event = []
    for event, (default, closeout) in enumerate(zip(schedule.default_dates, schedule.closeout_dates)):
        included = []
        row = [0.0] * len(ledger.path_ids)
        for payment, (payment_id, payment_date) in enumerate(zip(ledger.payment_ids, ledger.payment_dates)):
            if default < payment_date <= closeout and mpor_mode != "StickyDate":
                selected = []
                for path, amount in enumerate(ledger.amounts[payment]):
                    include = (mode == MporCashFlowMode.NONE_PAY.value
                               or mode == MporCashFlowMode.WE_PAY.value and amount > 0.0
                               or mode == MporCashFlowMode.THEY_PAY.value and amount < 0.0)
                    contribution = amount * accumulation.factors[event][payment][path] if include else 0.0
                    row[path] += contribution
                    selected.append(contribution != 0.0)
                if any(selected):
                    included.append(payment_id)
        amounts.append(tuple(row))
        included_by_event.append(tuple(included))
    policy_id = accumulation.policy_id
    if mpor_mode == "StickyDate":
        policy_id = f"{policy_id}:sticky-date-mark-includes-gap-flows"
    elif mode != MporCashFlowMode.NONE_PAY.value:
        policy_id = f"{policy_id}:{mode}"
    return GapCashflowPaths(
        default_dates=schedule.default_dates,
        closeout_dates=schedule.closeout_dates,
        amounts=tuple(amounts),
        currency=ledger.currency,
        path_ids=ledger.path_ids,
        identity=ledger.identity,
        convention="accumulated_to_closeout",
        deflation_status="raw",
        netting_set=ledger.netting_set,
        source_ledger_id=ledger.ledger_id,
        source_payment_ids=ledger.payment_ids,
        accumulation_policy_id=policy_id,
        included_payment_ids=tuple(included_by_event),
        cashflow_mode=mode,
        mpor_mode=mpor_mode,
        source_ledger_fingerprint=paid_cashflow_ledger_fingerprint(ledger),
    )
