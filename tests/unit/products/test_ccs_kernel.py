from datetime import date

import pytest

from ingot.products.ccs import ResetNotional


@pytest.mark.parametrize("base,quote,expected", [
    ("EUR", "USD", 100 / 1.2),
    ("USD", "EUR", 100 * 1.2),
])
def test_reset_notional_uses_explicit_fx_quote_orientation(base, quote, expected):
    contract = ResetNotional(foreign_currency="USD", foreign_amount=100,
        source_fx_index="USD/EUR", resolved_fx_index="USD/EUR",
        fixing_date=date(2027, 1, 4), domestic_currency="EUR",
        fx_base_currency=base, fx_quote_currency=quote)
    assert contract.amount(1.2) == pytest.approx(expected)
