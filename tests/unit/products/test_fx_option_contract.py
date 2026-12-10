from datetime import date

import pytest

from ingot.products.fx_option import FxOptionContract


def test_fx_option_contract_retains_exercise_settlement_and_premium_terms():
    contract = FxOptionContract(
        trade_id="fx-option",
        expiry=date(2027, 6, 30),
        option_type="put",
        bought_currency="gbp",
        bought_amount=1_000_000,
        sold_currency="usd",
        sold_amount=1_250_000,
        position=-1,
        counterparty="bank",
        netting_set="fx-net",
        style="Bermudan",
        settlement="Physical",
        settlement_method="PhysicalOTC",
        settlement_date=date(2027, 7, 2),
        exercise_dates=(date(2026, 6, 30), date(2027, 6, 30)),
        premium_amount=12_500,
        premium_currency="usd",
        premium_pay_date=date(2026, 1, 5),
    )

    assert contract.option_type == "Put"
    assert contract.call_put == "Put"
    assert contract.bought_currency == "GBP"
    assert contract.sold_currency == "USD"
    assert contract.strike == 1.25
    assert contract.position == -1
    assert contract.exercise_dates == (date(2026, 6, 30), date(2027, 6, 30))
    assert contract.settlement_method == "PhysicalOTC"
    assert contract.settlement_date == date(2027, 7, 2)
    assert contract.premium_amount == 12_500


def test_european_fx_option_requires_single_exercise_date():
    with pytest.raises(ValueError, match="exactly one exercise date"):
        FxOptionContract(
            trade_id="bad",
            expiry=date(2027, 6, 30),
            option_type="Call",
            bought_currency="GBP",
            bought_amount=1,
            sold_currency="USD",
            sold_amount=1.25,
            exercise_dates=(date(2026, 6, 30), date(2027, 6, 30)),
        )
