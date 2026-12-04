"""Explicit-factor accumulation of paid cashflows into each closeout gap."""
from __future__ import annotations

from .types import (CloseoutSchedule, GapCashflowAccumulationFactors,
                    GapCashflowPaths, PaidCashflowLedger)


def accumulate_gap_cashflows(
    ledger: PaidCashflowLedger,
    schedule: CloseoutSchedule,
    accumulation: GapCashflowAccumulationFactors,
) -> GapCashflowPaths:
    """Accumulate each signed payment on `(default, closeout]` with supplied factors.

    No factor, numeraire ratio, payment schedule, or policy identifier is inferred.
    The caller supplies a factor for every [default, payment, path] cell; factors
    for payments outside an event's gap are ignored.
    """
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
            if default < payment_date <= closeout:
                included.append(payment_id)
                for path in range(len(ledger.path_ids)):
                    row[path] += (ledger.amounts[payment][path]
                                  * accumulation.factors[event][payment][path])
        amounts.append(tuple(row))
        included_by_event.append(tuple(included))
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
        accumulation_policy_id=accumulation.policy_id,
        included_payment_ids=tuple(included_by_event),
    )
