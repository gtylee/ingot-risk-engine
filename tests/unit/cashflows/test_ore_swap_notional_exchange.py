from datetime import date

import pytest

from ingot.cashflows.ore_swap import SwapLegInput, evaluate_ore_swap_leg
from ingot.cashflows.ql_evaluation import DatedDiscountCurveInput
from ingot.cashflows.schedules import (
    ScheduleTerms, compile_schedule, notional_exchange_payment_dates,
)


@pytest.mark.parametrize(
    ("payer", "expected_initial", "expected_final"),
    [(True, 1_000_000, -1_000_000), (False, -1_000_000, 1_000_000)],
)
def test_plain_notional_exchanges_follow_source_dates_and_leg_sign(
        payer, expected_initial, expected_final):
    asof = date(2026, 3, 17)
    terms = ScheduleTerms(
        date(2026, 3, 20), date(2027, 3, 20), "6M", "TARGET", "MF", "MF",
        "Forward", False, 0, "TARGET", "MF", "ACT/360", 1_000_000, payer,
        fixed_rate=.03, notional_initial_exchange=True,
        notional_final_exchange=True, notional_payment_lag=2,
    )
    coupons = compile_schedule(terms)
    expected_dates = notional_exchange_payment_dates(terms, coupons)
    curve = DatedDiscountCurveInput(
        asof, "EUR-OIS", "fixture:discount", "A365F",
        ((asof, 1.0), (date(2028, 3, 17), .95)),
    )
    values = evaluate_ore_swap_leg(
        SwapLegInput("EXCHANGE", 1, "EUR", terms), asof=asof,
        global_fixings={}, discount_curve=curve, projection_curves={},
        today_fixing="projected", use_at_par_coupons_curves=True,
        use_at_par_coupons_trades=True,
    )
    exchanges = tuple(value for value in values if value.flow_type == "Notional")
    assert len(exchanges) == 2
    assert tuple(value.payment_date for value in exchanges) == expected_dates
    assert tuple(value.signed_amount for value in exchanges) == (
        expected_initial, expected_final,
    )
    assert all(value.signed_npv != 0 and not value.settled for value in exchanges)
