"""Explicit bridge from lifecycle paid rows to one-currency MPOR ledgers."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import json
from typing import Sequence

from ingot.lifecycle import CashflowId, LifecycleState
from ingot.scenario_identity import ScenarioIdentity
from .types import PaidCashflowLedger


@dataclass(frozen=True)
class LifecyclePaidLedgers:
    opening_settled: PaidCashflowLedger
    future_paid: PaidCashflowLedger
    plan_digest: str


def _cashflow_label(value: CashflowId) -> str:
    return json.dumps((value.trade_id, value.leg_no, value.cashflow_no),
                      ensure_ascii=False, separators=(",", ":"))


def paid_ledgers_from_lifecycle(
    states: Sequence[LifecycleState], *, identity: ScenarioIdentity,
    netting_set: str, currency: str, ledger_id: str, required_through: date,
    expected_plan_digest: str,
) -> LifecyclePaidLedgers:
    """Partition signed paid rows at asof, preserving CashflowId and path order.

    States must be replayed through the required closeout horizon by the caller.
    Opening rows never enter the future MPOR dividend ledger.
    """
    rows = tuple(states)
    if (not isinstance(identity, ScenarioIdentity) or len(rows) != len(identity.path_ids)
            or not isinstance(netting_set, str) or not netting_set.strip()
            or not isinstance(ledger_id, str) or not ledger_id.strip()):
        raise ValueError("states, identity, netting set and ledger id are required")
    if type(required_through) is not date or required_through < identity.clock_reference_date:
        raise ValueError("required_through must be an exact date on or after scenario asof")
    if (not isinstance(expected_plan_digest, str) or len(expected_plan_digest) != 64
            or any(ch not in "0123456789abcdef" for ch in expected_plan_digest)):
        raise ValueError("expected resolved plan digest must be a SHA-256 hex digest")
    code = currency.upper() if isinstance(currency, str) else ""
    if code != identity.base_currency or code != identity.measure_currency:
        raise ValueError("paid ledger currency must match scenario base and measure currencies")
    by_path = []
    for path_id, state in zip(identity.path_ids, rows):
        if (not isinstance(state, LifecycleState) or state.identity != identity
                or type(state.path_id) is not type(path_id) or state.path_id != path_id):
            raise ValueError("lifecycle states must match scenario identity and ordered paths")
        if state.plan_digest != expected_plan_digest:
            raise ValueError("lifecycle state resolved plan digest does not match expected common plan")
        if state.current_date < required_through:
            raise ValueError("lifecycle replay must reach the required closeout horizon")
        selected = {}
        for payment in state.paid_ledger:
            if payment.netting_set != netting_set:
                continue
            if payment.currency != code:
                raise ValueError("cross-currency paid cashflows are unsupported")
            if payment.cashflow_id in selected:
                raise ValueError("duplicate CashflowId in paid lifecycle ledger")
            if payment.payment_date > state.current_date:
                raise ValueError("paid cashflow date cannot exceed lifecycle replay date")
            selected[payment.cashflow_id] = payment
        by_path.append(selected)
    reference = by_path[0]
    keys = tuple(sorted(reference, key=lambda key: (reference[key].payment_date, key)))
    for selected in by_path[1:]:
        if set(selected) != set(reference) or any(selected[key].payment_date != reference[key].payment_date for key in keys):
            raise ValueError("paid cashflow IDs and payment dates must match across paths")

    def build(opening: bool) -> PaidCashflowLedger:
        chosen = tuple(key for key in keys
                       if (reference[key].payment_date <= identity.clock_reference_date) == opening)
        suffix = "opening" if opening else "future"
        return PaidCashflowLedger(
            ledger_id=f"{ledger_id}/{suffix}", netting_set=netting_set,
            payment_ids=tuple(_cashflow_label(key) for key in chosen),
            payment_dates=tuple(reference[key].payment_date for key in chosen),
            amounts=tuple(tuple(selected[key].signed_amount for selected in by_path) for key in chosen),
            currency=code, path_ids=identity.path_ids, identity=identity,
        )

    return LifecyclePaidLedgers(build(True), build(False), expected_plan_digest)
