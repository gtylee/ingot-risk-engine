"""Construct and evaluate dated term structures used by ORE risk grids."""
from dataclasses import dataclass
from datetime import date
from math import exp, isfinite, log
from typing import Literal, Sequence

import QuantLib as ql


DiscountGridInterpolation = Literal["LogLinear", "LinearZero"]
DiscountGridExtrapolation = Literal["FlatFwd", "FlatZero"]


@dataclass(frozen=True, slots=True)
class OREDiscountGridValue:
    """Immutable discount nodes with ORE's named interpolation semantics.

    This value object is intentionally separate from the live QuantLib curve
    factory below. It provides a small, testable bridge for validating ORE's
    curve arithmetic before the selected-market builder adopts a new recipe.
    Times are the source curve's year fractions and include the as-of node.
    """

    times: tuple[float, ...]
    discounts: tuple[float, ...]
    interpolation: DiscountGridInterpolation
    extrapolation: DiscountGridExtrapolation = "FlatFwd"

    def __post_init__(self) -> None:
        if (len(self.times) < 2 or len(self.times) != len(self.discounts)
                or self.times[0] != 0.0 or abs(self.discounts[0] - 1.0) > 1e-14
                or any(not isfinite(t) or t < 0.0 for t in self.times)
                or any(b <= a for a, b in zip(self.times, self.times[1:]))
                or any(not isfinite(d) or d <= 0.0 for d in self.discounts)):
            raise ValueError("ORE discount grid must have increasing positive nodes from (0, 1)")
        if self.interpolation not in {"LogLinear", "LinearZero"}:
            raise ValueError("unsupported ORE discount interpolation")
        if self.extrapolation not in {"FlatFwd", "FlatZero"}:
            raise ValueError("unsupported ORE discount extrapolation")

    def discount(self, time: float) -> float:
        """Evaluate a grid using pinned ORE's interpolation and tail rules."""
        t = float(time)
        if not isfinite(t) or t < 0.0:
            raise ValueError("discount time must be finite and non-negative")
        zero_rates = tuple(-log(self.discounts[1]) / self.times[1]
                           if i == 0 else -log(d) / node_time
                           for i, (node_time, d) in enumerate(zip(self.times, self.discounts)))
        if t > self.times[-1]:
            if self.extrapolation == "FlatZero":
                return exp(-zero_rates[-1] * t)
            if self.interpolation == "LogLinear":
                log_dfs = tuple(log(d) for d in self.discounts)
                forward = -(log_dfs[-1] - log_dfs[-2]) / (self.times[-1] - self.times[-2])
                return self.discounts[-1] * exp(-forward * (t - self.times[-1]))
            slope = ((zero_rates[-1] - zero_rates[-2])
                     / (self.times[-1] - self.times[-2]))
            forward = zero_rates[-1] + self.times[-1] * slope
            return self.discounts[-1] * exp(-forward * (t - self.times[-1]))
        if t == 0.0:
            return 1.0
        upper = next((i for i, node_time in enumerate(self.times) if node_time >= t),
                     len(self.times) - 1)
        if t == self.times[upper]:
            return self.discounts[upper]
        lower = upper - 1
        weight = (t - self.times[lower]) / (self.times[upper] - self.times[lower])
        if self.interpolation == "LogLinear":
            left, right = log(self.discounts[lower]), log(self.discounts[upper])
            return exp(left + weight * (right - left))
        left_zero = zero_rates[lower]
        right_zero = zero_rates[upper]
        zero = left_zero + weight * (right_zero - left_zero)
        return exp(-zero * t)


def sensitivity_linear_zero_curve_grid(asof: date, dates: Sequence[ql.Date],
                                       discounts: Sequence[float],
                                       day_counter: ql.DayCounter,
                                       calendar: ql.Calendar | None = None) -> ql.YieldTermStructure:
    """Build a bounded LinearZero candidate for points inside its grid.

    The returned curve deliberately does not enable extrapolation. The live
    sensitivity adapter remains fail-closed until its exact FlatFwd tail can
    be represented and propagated through all risk rebuilds.
    """
    if len(dates) != len(discounts) or not dates:
        raise ValueError("LinearZero candidate needs matching non-empty date and discount nodes")
    reference = ql.Date(asof.day, asof.month, asof.year)
    if any(day <= reference for day in dates) or any(
            later <= earlier for earlier, later in zip(dates, dates[1:])):
        raise ValueError("LinearZero candidate dates must increase after as-of")
    if any(not isfinite(float(value)) or float(value) <= 0.0 for value in discounts):
        raise ValueError("LinearZero candidate discounts must be finite and positive")
    times = tuple(float(day_counter.yearFraction(reference, day)) for day in dates)
    if any(not isfinite(time) or time <= 0.0 for time in times):
        raise ValueError("LinearZero candidate times must be finite and positive")
    rates = tuple(-log(float(discount)) / time for discount, time in zip(discounts, times))
    curve = ql.ZeroCurve([reference, *dates], [rates[0], *rates], day_counter,
                         calendar if calendar is not None else ql.TARGET(),
                         ql.Linear(), ql.Continuous, ql.Annual)
    return curve


def sensitivity_discount_curve(asof: date, dates: Sequence[ql.Date],
                               discounts: Sequence[float], day_counter: ql.DayCounter,
                               allows_extrapolation: bool,
                               calendar: ql.Calendar | None = None,
                               interpolation: DiscountGridInterpolation = "LogLinear"
                               ) -> ql.YieldTermStructure:
    """Construct the configured dated sensitivity curve.

    LinearZero returns the bounded candidate curve and intentionally does not
    enable extrapolation: its state-specific FlatFwd tail is not represented
    by QuantLib's ZeroCurve extrapolator.
    """
    if interpolation == "LinearZero":
        return sensitivity_linear_zero_curve_grid(asof, dates, discounts, day_counter, calendar)
    if interpolation != "LogLinear":
        raise ValueError(f"unsupported sensitivity curve interpolation {interpolation!r}")
    reference = ql.Date(asof.day, asof.month, asof.year)
    curve = ql.DiscountCurve(
        [reference, *dates], [1.0, *discounts], day_counter,
        calendar if calendar is not None else ql.TARGET())
    if allows_extrapolation:
        curve.enableExtrapolation()
    return curve


__all__ = ["DiscountGridExtrapolation", "DiscountGridInterpolation", "OREDiscountGridValue",
           "sensitivity_discount_curve", "sensitivity_linear_zero_curve_grid"]
