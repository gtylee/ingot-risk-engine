from datetime import date

import QuantLib as ql

from ingot.adapters.product_inputs.ore_exercise import (
    historical_exercise_settlement,
    resolve_ore_exercise_terms,
)
from ingot.lifecycle import (
    AsOfPaymentTreatment,
    CashflowId,
    EventKind,
    ExerciseSettlementObligation,
    PathObservation,
    advance,
    compile_lifecycle,
    initial_state,
)
from ingot.scenario_identity import ScenarioIdentity


ASOF = date(2025, 1, 2)
PAYMENT = date(2025, 1, 3)


def test_historical_exercise_becomes_pending_payment_and_replays_to_paid_ledger():
    xml = ("<OptionData><Style>European</Style><Settlement>Cash</Settlement>"
           "<ExerciseDates><ExerciseDate>2025-01-01</ExerciseDate></ExerciseDates>"
           "<ExerciseData><Date>2025-01-01</Date><Price>50.25</Price></ExerciseData>"
           "<PaymentData><Rules><Lag>2</Lag><Calendar>TARGET</Calendar>"
           "<Convention>Following</Convention><RelativeTo>Exercise</RelativeTo></Rules></PaymentData>"
           "</OptionData>")
    terms = resolve_ore_exercise_terms(xml, asof=ASOF, calendar_resolver=lambda _: ql.TARGET())
    obligation = historical_exercise_settlement(
        terms, cashflow_id=CashflowId("LEGACY_OPTION", 2, 0), netting_set="NS",
        currency="EUR", long_position=True)
    assert obligation == ExerciseSettlementObligation(
        CashflowId("LEGACY_OPTION", 2, 0), PAYMENT, "NS", "EUR", 50.25)

    plan = compile_lifecycle((), ASOF, exercise_settlements=(obligation,))
    assert [(event.kind, event.event_date) for event in plan.events] == [(EventKind.PAYMENT, PAYMENT)]
    identity = ScenarioIdentity("exercise-history", "EUR", "EUR", "NPV", ASOF,
                                "Actual/365 Fixed", (0,))
    state = initial_state(plan, identity, 0)
    assert state.remaining_cashflow_ids == (obligation.cashflow_id,)
    state = advance(plan, state, PathObservation(ASOF))
    state = advance(plan, state, PathObservation(PAYMENT))
    assert state.remaining_cashflow_ids == ()
    assert len(state.paid_ledger) == 1
    paid = state.paid_ledger[0]
    assert (paid.cashflow_id, paid.payment_date, paid.netting_set, paid.currency,
            paid.signed_amount) == (obligation.cashflow_id, PAYMENT, "NS", "EUR", 50.25)


def test_short_position_sign_and_asof_pending_policy_are_preserved():
    xml = ("<OptionData><Style>European</Style><Settlement>Cash</Settlement>"
           "<ExerciseDates><ExerciseDate>2025-01-01</ExerciseDate></ExerciseDates>"
           "<ExerciseData><Date>2025-01-01</Date><Price>50.25</Price></ExerciseData></OptionData>")
    terms = resolve_ore_exercise_terms(xml, asof=ASOF, calendar_resolver=lambda _: ql.TARGET())
    obligation = historical_exercise_settlement(
        terms, cashflow_id=CashflowId("SHORT_OPTION", 2, 0), netting_set="NS",
        currency="EUR", long_position=False)
    assert obligation.signed_amount == -50.25
    same_day = ExerciseSettlementObligation(
        obligation.cashflow_id, ASOF, obligation.netting_set, obligation.currency,
        obligation.signed_amount)
    plan = compile_lifecycle((), ASOF, asof_payment_treatment=AsOfPaymentTreatment.PENDING,
                             exercise_settlements=(same_day,))
    identity = ScenarioIdentity("exercise-history", "EUR", "EUR", "NPV", ASOF,
                                "Actual/365 Fixed", (1,))
    state = initial_state(plan, identity, 1)
    assert state.paid_ledger == ()
    state = advance(plan, state, PathObservation(ASOF))
    assert state.remaining_cashflow_ids == ()
    assert state.paid_ledger[0].signed_amount == -50.25


def test_american_history_preserves_ore_recorded_exercise_date():
    xml = ("<OptionData><Style>American</Style><Settlement>Cash</Settlement>"
           "<ExerciseDates><ExerciseDate>2025-01-01</ExerciseDate>"
           "<ExerciseDate>2026-01-01</ExerciseDate></ExerciseDates>"
           "<ExerciseData><Date>2025-04-01</Date><Price>10</Price></ExerciseData></OptionData>")
    terms = resolve_ore_exercise_terms(xml, asof=ASOF, calendar_resolver=lambda _: ql.TARGET())
    history = terms.historical_exercise
    assert history.recorded_date == date(2025, 4, 1)
    assert history.matched_exercise_date == history.recorded_date
    assert history.cash_payment_date == history.recorded_date
