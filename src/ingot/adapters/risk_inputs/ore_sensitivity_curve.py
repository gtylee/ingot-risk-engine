"""Construct the log-linear term structure common to ORE sensitivity grids."""
from datetime import date
from typing import Sequence

import QuantLib as ql


def sensitivity_discount_curve(asof: date, dates: Sequence[ql.Date],
                               discounts: Sequence[float], day_counter: ql.DayCounter,
                               allows_extrapolation: bool,
                               calendar: ql.Calendar | None = None) -> ql.YieldTermStructure:
    """Construct a dated ORE log-linear discount-factor grid."""
    reference = ql.Date(asof.day, asof.month, asof.year)
    curve = ql.DiscountCurve(
        [reference, *dates], [1.0, *discounts], day_counter,
        calendar if calendar is not None else ql.TARGET())
    if allows_extrapolation:
        curve.enableExtrapolation()
    return curve
