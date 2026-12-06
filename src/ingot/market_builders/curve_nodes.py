"""Typed construction of log-linear discount curves from frozen nodes."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from typing import Sequence

try:
    import QuantLib as ql
except ImportError as exc:
    raise RuntimeError("QuantLib-Python is required for curve construction") from exc


@dataclass(frozen=True, slots=True)
class DiscountCurveNodes:
    """Validated dated discount factors that can be reused across curve handles."""

    dates: tuple[date, ...]
    discounts: tuple[float, ...]

    def __post_init__(self) -> None:
        dates = tuple(self.dates)
        discounts = tuple(float(value) for value in self.discounts)
        if (len(dates) < 2 or len(dates) != len(discounts)
                or any(not isinstance(day, date) for day in dates)
                or any(right <= left for left, right in zip(dates, dates[1:]))
                or any(not isfinite(value) or value <= 0 for value in discounts)):
            raise ValueError("discount curve nodes must be finite, positive, and strictly dated")
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "discounts", discounts)

    @classmethod
    def from_quantlib(cls, dates: Sequence[ql.Date], discounts: Sequence[float]
                      ) -> "DiscountCurveNodes":
        return cls(
            tuple(date(day.year(), day.month(), day.dayOfMonth()) for day in dates),
            tuple(float(value) for value in discounts),
        )

    def to_quantlib(self, day_counter: ql.DayCounter, *, extrapolate: bool = True
                    ) -> ql.YieldTermStructure:
        curve = ql.DiscountCurve(
            [ql.Date.from_date(day) for day in self.dates], list(self.discounts), day_counter)
        if extrapolate:
            curve.enableExtrapolation()
        return curve


def build_discount_ratio_curve(
    asof: ql.Date,
    discount_curve: ql.YieldTermStructure,
    numerator_curve: ql.YieldTermStructure,
    denominator_curve: ql.YieldTermStructure,
    day_counter: ql.DayCounter,
    *,
    extrapolate: bool,
) -> ql.YieldTermStructure:
    """Build D(t) * N(t) / Q(t) on the union of the source node dates."""
    dates = {asof}
    for curve in (discount_curve, denominator_curve, numerator_curve):
        dates.update(curve.dates())
    ordered_dates = sorted(dates)
    values = [
        discount_curve.discount(day, extrapolate)
        * numerator_curve.discount(day, extrapolate)
        / denominator_curve.discount(day, extrapolate)
        for day in ordered_dates
    ]
    result = ql.DiscountCurve(ordered_dates, values, day_counter)
    if extrapolate:
        result.enableExtrapolation()
    return result


__all__ = ["DiscountCurveNodes", "build_discount_ratio_curve"]
