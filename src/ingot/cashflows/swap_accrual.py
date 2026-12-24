"""Accrued interest of an already evaluated, simple ordinary swap coupon."""
from __future__ import annotations

from datetime import date

import QuantLib as ql

from ingot.conventions.daycounts import day_counter
from ingot.domain import CompiledCashflow, SwapLeg


def signed_swap_coupon_accrual(flow: CompiledCashflow, leg: SwapLeg, asof: date) -> float:
    """Calculate ORE's signed coupon accrual without resolving a fixing again.

    A coupon accrues to its contractual accrual end, not its payment date.
    Eligibility for the report (including payment-date inclusion) is owned
    upstream. The ordinary compiler supports neither ex-coupon periods nor
    reference-period-dependent day counters.
    """
    if asof <= flow.accrual_start or asof > flow.pay_date:
        return 0.0
    counter = day_counter(leg.day_count)
    qdate = ql.Date.from_date
    start, end = qdate(flow.accrual_start), qdate(flow.accrual_end)
    if leg.leg_type == "fixed":
        coupon = ql.FixedRateCoupon(qdate(flow.pay_date), flow.notional, flow.coupon,
                                    counter, start, end)
        amount = coupon.accruedAmount(qdate(asof))
    else:
        partial = counter.yearFraction(start, qdate(min(asof, flow.accrual_end)))
        amount = flow.notional * flow.coupon * partial
    return -amount if flow.payer else amount
