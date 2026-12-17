from datetime import date

import pytest

from ingot.domain import EvaluatedFXForward, FXForward
from ingot.reports.ore_cashflow import fx_forward_cashflow_rows


def test_physical_fx_forward_rows_keep_signed_local_legs_and_pricing_factors():
    maturity = date(2026, 3, 2)
    trade = FXForward("F", "CP", "NS", maturity, "EUR", 1_000_000,
                      "USD", 1_100_000)
    evaluated = EvaluatedFXForward("F", .96, .80, 1.0, .88, "EUR", "EUR",
                                   1_000_000, maturity)

    received, paid = fx_forward_cashflow_rows(trade, evaluated, "EUR")

    assert (received.trade_id, received.leg_no, received.currency, received.amount) == (
        "F", 0, "EUR", 1_000_000)
    assert (paid.trade_id, paid.leg_no, paid.currency, paid.amount) == (
        "F", 1, "USD", -1_100_000)
    assert received.payment_date == paid.payment_date == maturity
    assert received.discount_factor == .96 and received.present_value == 960_000
    assert received.fx_rate_local_to_base == 1.0
    assert received.present_value_base == 960_000
    assert paid.discount_factor == .80 and paid.present_value == -880_000
    assert paid.fx_rate_local_to_base == .88
    assert paid.present_value_base == pytest.approx(-774_400)


def test_cash_settled_forward_is_not_rendered_as_physical_currency_legs():
    maturity = date(2026, 3, 2)
    trade = FXForward(
        "F", "CP", "NS", maturity, "EUR", 1_000_000, "USD", 1_100_000,
        settlement="Cash", settlement_currency="EUR", fixing_index="EUR-USD",
        fixing_date=date(2026, 2, 27), payment_date=maturity,
    )
    evaluated = EvaluatedFXForward("F", .96, .80, 1.0, .88, "EUR", "EUR",
                                   1_000_000, maturity)

    with pytest.raises(ValueError, match="cash-settled FX-forward cashflow rows are not supported"):
        fx_forward_cashflow_rows(trade, evaluated, "EUR")
