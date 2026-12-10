import pytest

from ingot.errors import UnsupportedInputError
from ingot.market.fx_delta_smile import FxDeltaSmile


def test_forward_delta_rr_bf_resolves_ordered_smile_and_quote_convention():
    smile = FxDeltaSmile(
        spot=1.1, domestic_discount=0.96, foreign_discount=0.98,
        expiry_time=1.0, atm_volatility=0.12, risk_reversal=0.02,
        butterfly=0.005, delta=0.25, delta_type="Forward", atm_type="AtmForward",
    )
    nodes = smile.strike_nodes()
    assert len(nodes) == 3
    assert nodes[0][0] < nodes[1][0] < nodes[2][0]
    assert nodes[0][1] == pytest.approx(0.115)
    assert nodes[1][1] == pytest.approx(0.12)
    assert nodes[2][1] == pytest.approx(0.135)
    assert nodes[1][0] == pytest.approx(smile.forward)


def test_premium_adjusted_forward_delta_resolves_distinct_strikes():
    standard = FxDeltaSmile(
        spot=1.1, domestic_discount=0.96, foreign_discount=0.98,
        expiry_time=1.0, atm_volatility=0.12, risk_reversal=0.01,
        butterfly=0.002, delta_type="Forward",
    )
    premium_adjusted = FxDeltaSmile(
        spot=1.1, domestic_discount=0.96, foreign_discount=0.98,
        expiry_time=1.0, atm_volatility=0.12, risk_reversal=0.01,
        butterfly=0.002, delta_type="PaForward",
    )
    assert premium_adjusted.strike_nodes()[0][0] != pytest.approx(standard.strike_nodes()[0][0])


def test_nonpositive_wing_volatility_is_rejected():
    with pytest.raises(ValueError, match="non-positive wing"):
        FxDeltaSmile(
            spot=1.1, domestic_discount=0.96, foreign_discount=0.98,
            expiry_time=1.0, atm_volatility=0.01, risk_reversal=0.04,
            butterfly=0.0,
        )
