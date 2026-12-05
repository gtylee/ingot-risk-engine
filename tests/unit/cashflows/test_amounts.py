import pytest

from ingot.cashflows.amounts import discounted_cashflow_value, signed_coupon_amount


def test_signed_coupon_amount_and_local_to_base_discount_are_explicit():
    amount = signed_coupon_amount(2_000_000, .25, .04, True)
    assert amount == -20_000
    assert discounted_cashflow_value(amount, .95, 1.2) == pytest.approx(-22_800)


@pytest.mark.parametrize("discount,fx", [(0.0, 1.0), (1.0, 0.0), (float("nan"), 1.0)])
def test_discounted_cashflow_rejects_invalid_market_factors(discount, fx):
    with pytest.raises(ValueError, match="cashflow amount|discount factor|FX conversion"):
        discounted_cashflow_value(100, discount, fx)


def test_cashflow_kernels_reject_nonnumeric_inputs():
    with pytest.raises(ValueError, match="notional must be finite"):
        signed_coupon_amount("large", .25, .04, True)
    with pytest.raises(ValueError, match="discount factor must be finite"):
        discounted_cashflow_value(100, "near", 1.0)
