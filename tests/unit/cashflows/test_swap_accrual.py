from datetime import date

import pytest

from ingot.cashflows.swap_accrual import signed_swap_coupon_accrual
from ingot.domain import CompiledCashflow, SwapLeg


@pytest.mark.parametrize("kind,payer,day_count,divisor", [
    ("fixed", False, "Actual/365(Fixed)", 365),
    ("fixed", True, "Actual/360", 360),
    ("float", True, "Actual/365(Fixed)", 365),
    ("float", False, "Actual/360", 360),
])
def test_swap_coupon_accrues_to_period_end_but_not_beyond_payment(kind, payer, day_count, divisor):
    start, end, pay = date(2026, 1, 2), date(2026, 4, 2), date(2026, 4, 7)
    terms = {"fixed_rate": 0.043} if kind == "fixed" else {"index": "GBP-LIBOR-3M", "spread": 0.001}
    leg = SwapLeg(payer, "GBP", 1_000_000, kind, start, end, "3M", "UK", "Following",
                  "Following", day_count, **terms)
    # Floating fixing + spread has already been evaluated and stays in flow.coupon.
    rate = 0.043
    flow = CompiledCashflow("test", 0, 1, pay, start, end, (end-start).days/divisor,
                            leg.notional, rate, payer, "GBP", 0.99,
                            date(2025, 12, 30) if kind == "float" else None,
                            0.042 if kind == "float" else None)
    sign = -1 if payer else 1
    middle = date(2026, 2, 2)
    assert signed_swap_coupon_accrual(flow, leg, date(2026, 1, 1)) == 0
    assert signed_swap_coupon_accrual(flow, leg, start) == 0
    assert signed_swap_coupon_accrual(flow, leg, middle) == pytest.approx(
        sign * leg.notional * rate * (middle-start).days/divisor, abs=1e-9)
    full = sign * leg.notional * rate * (end-start).days/divisor
    for asof in (end, date(2026, 4, 6), pay):
        assert signed_swap_coupon_accrual(flow, leg, asof) == pytest.approx(full, abs=1e-9)
    assert signed_swap_coupon_accrual(flow, leg, date(2026, 4, 8)) == 0
