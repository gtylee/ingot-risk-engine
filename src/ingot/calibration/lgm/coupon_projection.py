"""Overnight coupon geometry and source helper's deterministic forecast amount."""
from datetime import date
from math import isfinite, log

import QuantLib as ql

from ingot.calibration.lgm.types import (
    FloatingCoupon, OvernightFloatingCoupon,
)


def resolve_overnight_coupons(
        schedule: ql.Schedule, index: ql.OvernightIndex,
        averaging_method: str,
) -> tuple[OvernightFloatingCoupon, ...]:
    """Use the exact ORE SwaptionHelper O/N leg flags and coupon endpoints."""
    averaging = (ql.RateAveraging.Compound if averaging_method == "compound"
                 else ql.RateAveraging.Simple)
    leg = ql.OvernightLeg(
        [1.0], schedule, index, paymentConvention=ql.Following,
        telescopicValueDates=True, averagingMethod=averaging, paymentLag=0,
    )
    coupons = []
    for flow in leg:
        coupon = ql.as_overnight_indexed_coupon(flow)
        values = coupon.valueDates()
        fixings = coupon.fixingDates()
        if not values or not fixings or coupon.averagingMethod() != averaging:
            raise ValueError("invalid native overnight helper coupon")
        def day(d): return date(d.year(), d.month(), d.dayOfMonth())
        coupons.append(OvernightFloatingCoupon(
            day(coupon.accrualStartDate()), day(coupon.accrualEndDate()),
            day(fixings[0]), day(values[0]), day(values[-1]), day(coupon.date()),
            float(coupon.accrualPeriod()), averaging_method,
            float(coupon.spread()),
        ))
    return tuple(coupons)


def projected_coupon_amount(coupon: FloatingCoupon | OvernightFloatingCoupon,
                            projection) -> float:
    """Forecast a unit-notional coupon using its actual native helper semantics.

    Native QL SwaptionHelper builds O/N swaps with telescopic value dates. For
    future simple-average coupons, QL's zero-convexity-adjustment approximation
    is log(P(start)/P(end)). For compound coupons it is the discount ratio
    less one. Preserve those native source conventions explicitly.
    """
    start = float(projection.discount_date(coupon.value_date))
    end = float(projection.discount_date(coupon.projection_maturity_date))
    if not all(isfinite(x) and x > 0 for x in (start, end)):
        raise ValueError("floating schedule discount factors must be finite and positive")
    if isinstance(coupon, OvernightFloatingCoupon):
        amount = log(start / end) if coupon.averaging_method == "simple_telescopic" else start / end - 1.0
    else:
        amount = (start / end - 1.0) * (coupon.coupon_accrual / coupon.projection_accrual)
    return amount + coupon.spread * coupon.coupon_accrual
