from datetime import date

import pytest

from ingot.collateral import (
    CloseoutSchedule, GapCashflowAccumulationFactors, MporCashFlowMode, PaidCashflowLedger,
    accumulate_gap_cashflows,
)
from ingot.scenario_identity import ScenarioIdentity

D = lambda n: date(2025, 1, n)


def setup_inputs():
    identity = ScenarioIdentity("gap-run", "EUR", "EUR", "risk_neutral", D(1),
                                "ACT/365", (11, 22))
    schedule = CloseoutSchedule((D(2), D(3)), (D(3), D(4)))
    ledger = PaidCashflowLedger(
        ledger_id="pay-ledger-01", netting_set="ns-1",
        payment_ids=("at-default-1", "at-closeout-1", "at-default-2", "at-closeout-2", "after"),
        payment_dates=(D(2), D(3), D(3), D(4), D(5)),
        amounts=((100, 200), (10, -20), (300, 400), (-4, 8), (900, 900)),
        currency="EUR", path_ids=identity.path_ids, identity=identity,
    )
    accumulation = GapCashflowAccumulationFactors(
        ledger_id=ledger.ledger_id, policy_id="policy-2025-01",
        payment_ids=ledger.payment_ids,
        default_dates=schedule.default_dates, closeout_dates=schedule.closeout_dates,
        factors=(
            ((1, 1), (1.1, 1.1), (1, 1), (1, 1), (1, 1)),
            ((1, 1), (1, 1), (1, 1), (1.2, 1.2), (1, 1)),
        ),
        currency="EUR", path_ids=identity.path_ids, identity=identity,
    )
    return identity, schedule, ledger, accumulation


def test_signed_cashflows_accumulate_once_on_open_closed_gap_boundaries():
    identity, schedule, ledger, accumulation = setup_inputs()
    gaps = accumulate_gap_cashflows(ledger, schedule, accumulation)
    assert gaps.amounts == ((311, 378), (-4.8, 9.6))
    assert gaps.included_payment_ids == (("at-closeout-1", "at-default-2"), ("at-closeout-2",))
    assert gaps.netting_set == "ns-1"
    assert gaps.source_ledger_id == "pay-ledger-01"
    assert gaps.accumulation_policy_id == "policy-2025-01"
    assert gaps.identity == identity


@pytest.mark.parametrize(
    ("mode", "expected", "included"),
    [
        (MporCashFlowMode.NONE_PAY, (311.0, 378.0), ("at-closeout-1", "at-default-2")),
        (MporCashFlowMode.WE_PAY, (311.0, 400.0), ("at-closeout-1", "at-default-2")),
        (MporCashFlowMode.THEY_PAY, (0.0, -22.0), ("at-closeout-1",)),
        (MporCashFlowMode.BOTH_PAY, (0.0, 0.0), ()),
    ],
)
def test_ore_mpor_cashflow_modes_select_signed_gap_flows_once(mode, expected, included):
    _, schedule, ledger, accumulation = setup_inputs()
    gaps = accumulate_gap_cashflows(ledger, schedule, accumulation, cashflow_mode=mode)

    assert gaps.amounts[0] == expected
    assert gaps.cashflow_mode == mode.value
    assert gaps.mpor_mode == "ActualDate"
    assert gaps.included_payment_ids[0] == included


def test_sticky_date_nonepay_keeps_gap_cashflows_in_closeout_marks_without_readding():
    _, schedule, ledger, accumulation = setup_inputs()
    gaps = accumulate_gap_cashflows(ledger, schedule, accumulation,
                                    cashflow_mode="NonePay", mpor_mode="StickyDate")

    assert gaps.amounts == ((0.0, 0.0), (0.0, 0.0))
    assert gaps.included_payment_ids == ((), ())
    assert gaps.cashflow_mode == "NonePay"
    assert gaps.mpor_mode == "StickyDate"
    assert gaps.accumulation_policy_id.endswith("sticky-date-mark-includes-gap-flows")

    with pytest.raises(ValueError, match="only NonePay"):
        accumulate_gap_cashflows(ledger, schedule, accumulation,
                                 cashflow_mode="WePay", mpor_mode="StickyDate")


def test_cashflow_ids_cannot_repeat_in_originating_ledger():
    identity, _, ledger, _ = setup_inputs()
    with pytest.raises(ValueError, match="unique"):
        PaidCashflowLedger(
            ledger_id=ledger.ledger_id, netting_set=ledger.netting_set,
            payment_ids=("duplicate", "duplicate"), payment_dates=(D(2), D(3)),
            amounts=((1, 1), (2, 2)), currency="EUR", path_ids=identity.path_ids,
            identity=identity,
        )


def test_empty_signed_payment_ledger_is_a_valid_zero_gap():
    identity, schedule, _, _ = setup_inputs()
    ledger = PaidCashflowLedger(
        ledger_id="empty-paid-ledger", netting_set="ns-1", payment_ids=(), payment_dates=(),
        amounts=(), currency="EUR", path_ids=identity.path_ids, identity=identity,
    )
    factors = GapCashflowAccumulationFactors(
        ledger_id=ledger.ledger_id, policy_id="empty-ledger-policy", payment_ids=(),
        default_dates=schedule.default_dates, closeout_dates=schedule.closeout_dates,
        factors=((), ()), currency="EUR", path_ids=identity.path_ids, identity=identity,
    )
    gaps = accumulate_gap_cashflows(ledger, schedule, factors)
    assert gaps.amounts == ((0.0, 0.0), (0.0, 0.0))
    assert gaps.included_payment_ids == ((), ())
    assert gaps.source_payment_ids == ()


def test_accumulation_factors_must_bind_to_exact_ledger_policy_identity_and_axes():
    identity, schedule, ledger, accumulation = setup_inputs()
    wrong_ledger = GapCashflowAccumulationFactors(
        ledger_id="other-ledger", policy_id=accumulation.policy_id,
        payment_ids=accumulation.payment_ids, default_dates=schedule.default_dates,
        closeout_dates=schedule.closeout_dates, factors=accumulation.factors,
        currency="EUR", path_ids=identity.path_ids, identity=identity,
    )
    with pytest.raises(ValueError, match="originating payment ledger"):
        accumulate_gap_cashflows(ledger, schedule, wrong_ledger)
    wrong_policy_axes = GapCashflowAccumulationFactors(
        ledger_id=ledger.ledger_id, policy_id="policy-x", payment_ids=ledger.payment_ids,
        default_dates=(D(2),), closeout_dates=(D(3),), factors=(accumulation.factors[0],),
        currency="EUR", path_ids=identity.path_ids, identity=identity,
    )
    with pytest.raises(ValueError, match="axes must exactly match"):
        accumulate_gap_cashflows(ledger, schedule, wrong_policy_axes)


def test_accumulation_requires_explicit_positive_factor_cube():
    identity, schedule, ledger, accumulation = setup_inputs()
    with pytest.raises(ValueError, match="positive"):
        GapCashflowAccumulationFactors(
            ledger_id=ledger.ledger_id, policy_id="explicit-policy",
            payment_ids=ledger.payment_ids, default_dates=schedule.default_dates,
            closeout_dates=schedule.closeout_dates,
            factors=(((1, 1),) * len(ledger.payment_ids), ((1, 1),) * (len(ledger.payment_ids)-1) + ((0, 1),)),
            currency="EUR", path_ids=identity.path_ids, identity=identity,
        )
