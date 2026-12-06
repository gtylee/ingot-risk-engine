from __future__ import annotations

import pytest

from ingot.market.fx import fx_spot_conversion_factor


def test_spot_conversion_uses_direct_or_inverse_selected_quote():
    quotes = {("EUR", "USD"): 1.2}
    assert fx_spot_conversion_factor(quotes, "EUR", "USD") == pytest.approx(1.2)
    assert fx_spot_conversion_factor(quotes, "USD", "EUR") == pytest.approx(1 / 1.2)
    assert fx_spot_conversion_factor({}, "CAD", "CAD") == 1.0


def test_spot_conversion_fails_closed_without_a_direct_quote_or_with_bad_quotes():
    with pytest.raises(ValueError, match="no direct or inverse FX spot"):
        fx_spot_conversion_factor({("EUR", "USD"): 1.2}, "GBP", "USD")
    with pytest.raises(ValueError, match="positive and finite"):
        fx_spot_conversion_factor({("EUR", "USD"): 0.0}, "USD", "EUR")
    with pytest.raises(ValueError, match="direct and inverse FX spots disagree"):
        fx_spot_conversion_factor(
            {("EUR", "USD"): 1.2, ("USD", "EUR"): 0.9}, "USD", "EUR",
        )
