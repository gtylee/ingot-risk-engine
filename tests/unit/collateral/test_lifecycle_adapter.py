from datetime import date

import pytest

from ingot.collateral import (CloseoutSchedule, GapCashflowAccumulationFactors,
                              accumulate_gap_cashflows)
from ingot.collateral.lifecycle_adapter import paid_ledgers_from_lifecycle
from ingot.lifecycle import CashflowId, LifecycleState, PaidCashflow
from ingot.scenario_identity import ScenarioIdentity

D = lambda n: date(2025, 1, n)
IDENTITY = ScenarioIdentity("lifecycle-mpor", "EUR", "EUR", "risk_neutral", D(1),
                            "ACT/365", (1, 2))
DIGEST = "0" * 64


def state(path, future=True):
    entries = [PaidCashflow(CashflowId("swap", 0, 0), IDENTITY, path, "ns", D(1), "EUR", 9)]
    if future:
        entries.extend((
            PaidCashflow(CashflowId("swap", 0, 1), IDENTITY, path, "ns", D(2), "EUR", 100 * path),
            PaidCashflow(CashflowId("swap", 0, 2), IDENTITY, path, "ns", D(3), "EUR", -10 * path),
        ))
    return LifecycleState(D(1), D(4), IDENTITY, path, "0" * 64, {}, (), tuple(entries))


def test_opening_settled_history_is_separate_from_future_gap_dividends():
    ledgers = paid_ledgers_from_lifecycle((state(1), state(2)), identity=IDENTITY,
                                          netting_set="ns", currency="EUR", ledger_id="life-1",
                                          required_through=D(3), expected_plan_digest=DIGEST)
    assert ledgers.plan_digest == DIGEST
    assert ledgers.opening_settled.payment_dates == (D(1),)
    assert ledgers.future_paid.payment_dates == (D(2), D(3))
    assert ledgers.future_paid.amounts == ((100, 200), (-10, -20))
    assert ledgers.future_paid.payment_ids == ('["swap",0,1]', '["swap",0,2]')
    schedule = CloseoutSchedule((D(2),), (D(3),))
    factors = GapCashflowAccumulationFactors(
        ledgers.future_paid.ledger_id, "explicit-factor-1", ledgers.future_paid.payment_ids,
        schedule.default_dates, schedule.closeout_dates,
        (((1, 1), (1, 1)),), "EUR", IDENTITY.path_ids, IDENTITY,
    )
    gaps = accumulate_gap_cashflows(ledgers.future_paid, schedule, factors)
    assert gaps.amounts == ((-10, -20),)  # payment at default is excluded
    assert gaps.included_payment_ids == (('["swap",0,2]',),)


def test_empty_future_ledger_is_valid_and_path_order_is_checked():
    ledgers = paid_ledgers_from_lifecycle((state(1, False), state(2, False)), identity=IDENTITY,
                                          netting_set="ns", currency="EUR", ledger_id="life-empty",
                                          required_through=D(3), expected_plan_digest=DIGEST)
    assert ledgers.future_paid.payment_ids == ()
    with pytest.raises(ValueError, match="ordered paths"):
        paid_ledgers_from_lifecycle((state(2), state(1)), identity=IDENTITY,
                                    netting_set="ns", currency="EUR", ledger_id="wrong",
                                    required_through=D(3), expected_plan_digest=DIGEST)
    with pytest.raises(ValueError, match="currency"):
        paid_ledgers_from_lifecycle((state(1), state(2)), identity=IDENTITY,
                                    netting_set="ns", currency="USD", ledger_id="wrong",
                                    required_through=D(3), expected_plan_digest=DIGEST)
    with pytest.raises(ValueError, match="replay must reach"):
        paid_ledgers_from_lifecycle((state(1), state(2)), identity=IDENTITY,
                                    netting_set="ns", currency="EUR", ledger_id="wrong",
                                    required_through=D(5), expected_plan_digest=DIGEST)


def test_mixed_resolved_plans_reject_even_with_same_cashflow_ids_and_identity():
    from dataclasses import replace

    # Two notionals can resolve to identical CashflowIds and dates. The digest
    # binds the economic plan independently of those identifiers.
    def with_notional(path, notional, digest):
        initial = state(path)
        paid = tuple(replace(row, signed_amount=notional if row.cashflow_id.cashflow_no == 1
                             else row.signed_amount) for row in initial.paid_ledger)
        return replace(initial, paid_ledger=paid, plan_digest=digest)

    one_million = with_notional(1, 1_000_000, DIGEST)
    two_million = with_notional(2, 2_000_000, "1" * 64)
    with pytest.raises(ValueError, match="resolved plan digest"):
        paid_ledgers_from_lifecycle((one_million, two_million), identity=IDENTITY,
                                    netting_set="ns", currency="EUR", ledger_id="mixed",
                                    required_through=D(3), expected_plan_digest=DIGEST)
    with pytest.raises(ValueError, match="resolved plan digest"):
        paid_ledgers_from_lifecycle((one_million, state(2)), identity=IDENTITY,
                                    netting_set="ns", currency="EUR", ledger_id="wrong-plan",
                                    required_through=D(3), expected_plan_digest="2" * 64)
