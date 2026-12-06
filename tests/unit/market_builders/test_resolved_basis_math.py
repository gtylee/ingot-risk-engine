import pytest

from ingot.market_builders.basis_cashflows import (
    CompoundedBasisCoupon,
    DiscountedCashflow,
    ResettableBasisCoupon,
    fair_compounded_basis_spread,
    fair_resettable_basis_spread,
)
from ingot.market_builders.root_finding import solve_bisection


def test_compounded_basis_spread_uses_resolved_simple_observations():
    pay = (DiscountedCashflow(10.0, 0.9),)
    receive = (CompoundedBasisCoupon((0.10, 0.20), (0.5, 0.5), 0.8, 1.0),)
    expected = (9.0 - ((1.0 + 0.10 * 0.5) * (1.0 + 0.20 * 0.5) - 1.0) * 0.8) / 0.8
    assert fair_compounded_basis_spread(pay, receive) == pytest.approx(expected, abs=1e-15)


def test_resettable_basis_spread_includes_reset_principal_exchange():
    coupons = (
        ResettableBasisCoupon(
            0.01, 0.97, 0.25, 0.02, 0.96, 0.99, 0.98, 0.985, 0.995, 0.992),
        ResettableBasisCoupon(
            0.015, 0.93, 0.25, 0.025, 0.92, 0.98, 0.95, 0.975, 0.995, 0.985),
    )
    spot = 1.2
    ref_start, ref_end = 0.99, 0.90
    reference_pv = -ref_start + ref_end
    reset_pv = 0.0
    annuity = 0.0
    for row in coupons:
        notional = (spot * row.reference_start_discount / row.reset_start_discount
                    * row.reset_reset_discount / row.reference_reset_discount)
        reference_pv += row.reference_coupon_amount * row.reference_payment_discount
        reset_pv += notional * (
            row.reset_coupon_amount * row.reset_payment_discount
            - row.reset_start_discount + row.reset_end_discount)
        annuity += row.reference_accrual_fraction * row.reference_payment_discount
    expected = (reset_pv / spot - reference_pv) / annuity
    actual = fair_resettable_basis_spread(spot, ref_start, ref_end, coupons)
    assert actual == pytest.approx(expected, abs=1e-15)


def test_shared_bisection_returns_root_and_residual():
    root, residual = solve_bisection(lambda x: x * x - 2.0, 1.0, 2.0, iterations=64)
    assert root == pytest.approx(2.0**0.5, abs=2e-15)
    assert residual == pytest.approx(0.0, abs=2e-15)


def test_bisection_rejects_unbracketed_or_nonfinite_function():
    with pytest.raises(ValueError, match="not bracketed"):
        solve_bisection(lambda x: x * x + 1.0, -1.0, 1.0, iterations=8)
    with pytest.raises(ValueError, match="non-finite"):
        solve_bisection(lambda _: float("nan"), -1.0, 1.0, iterations=8)


def test_resolved_basis_cashflow_inputs_reject_invalid_discount_factors():
    with pytest.raises(ValueError, match="discount factor"):
        DiscountedCashflow(1.0, 0.0)
    with pytest.raises(ValueError, match="compounded coupon"):
        CompoundedBasisCoupon((0.01,), (), 0.99, 0.25)
