"""ORE exercise coupon participation on a declared model clock."""
from __future__ import annotations

from datetime import date
from math import isfinite
from typing import Sequence

import QuantLib as ql


def coupon_fraction(*, start: float, end: float, notice: float, notice_days: int) -> float:
    """Native NumericLgmMultiLegOptionEngine's clipped broken-coupon ratio."""
    if (not all(map(isfinite, (start, end, notice))) or end <= start
            or type(notice_days) is not int or notice_days < 0):
        raise ValueError("ordered coupon times and nonnegative notice lag required")
    return max(0., min(1., (end-notice-notice_days/365.25)/(end-start)))


def coupon_participation(coupons, notices: Sequence[date], *, mid_coupon: bool,
                         asof: date, clock: ql.DayCounter, notice_calendar: ql.Calendar,
                         notice_days: int, notice_convention: int) -> tuple[tuple[float,...],...]:
    """Resolve retained participation per event while preserving original cashflow dates.

    For the native broken-coupon convention, include a coupon until its end
    less the business-day notice period. Prorate its original amount on the
    explicit model clock, retaining its original fixing and payment dates.
    """
    reference = ql.Date.from_date(asof)
    result = []
    for value in notices:
        notice = ql.Date.from_date(value)
        fractions = []
        for coupon in coupons:
            start, end = coupon.accrualStartDate(), coupon.accrualEndDate()
            if not mid_coupon:
                fraction = 1. if start >= notice else 0.
            elif notice > notice_calendar.advance(end, -notice_days, ql.Days, notice_convention):
                fraction = 0.
            else:
                fraction = coupon_fraction(start=clock.yearFraction(reference,start),
                    end=clock.yearFraction(reference,end), notice=clock.yearFraction(reference,notice),
                    notice_days=notice_days)
            fractions.append(fraction)
        result.append(tuple(fractions))
    return tuple(result)
