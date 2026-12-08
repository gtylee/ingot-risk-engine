"""Native deliverable forward notional uses forward-equivalent economic size."""
import pytest

from ingot.market.fx import physical_fx_forward_notional


def test_physical_notional_chooses_larger_leg_using_forward_and_native_tie_rule():
    notional = physical_fx_forward_notional
    assert notional("EUR", 1e6, "JPY", 130e6, 128.) == (130e6, "JPY")
    assert notional("JPY", 130e6, "EUR", 1e6, 1/128.) == (130e6, "JPY")
    assert notional("EUR", 1e6, "JPY", 130e6, 132.) == (1e6, "EUR")
    assert notional("JPY", 130e6, "EUR", 1e6, 1/132.) == (1e6, "EUR")
    # Engine currency1 is sold; strict comparison selects bought on equality.
    assert notional("EUR", 1e6, "USD", 1.25e6, 1.25) == (1e6, "EUR")
    assert notional("USD", 1.25e6, "EUR", 1e6, .8) == (1.25e6, "USD")


@pytest.mark.parametrize("fair", (float("nan"), float("inf"), 0., -1.))
def test_notional_rejects_invalid_forward_rate(fair):
    with pytest.raises(ValueError, match="positive finite"):
        physical_fx_forward_notional("EUR", 100., "JPY", 1800., fair)
