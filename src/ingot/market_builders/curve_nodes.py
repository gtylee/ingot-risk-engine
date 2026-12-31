"""Typed construction of log-linear discount curves from frozen nodes."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from operator import add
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
        # Only this constructor owns a fixed, jump-free node snapshot.
        # QuantLib Python does not expose a discount curve's jump list.
        curve._ingot_owned_discount_nodes = self
        return curve


def _discount_ratio_dependencies(
    base_curve: ql.YieldTermStructure,
    numerator_curve: ql.YieldTermStructure,
    denominator_curve: ql.YieldTermStructure,
) -> tuple[ql.YieldTermStructure, ...]:
    curves = (base_curve, numerator_curve, denominator_curve)
    if any(not isinstance(curve, ql.YieldTermStructure) for curve in curves):
        raise TypeError("DiscountRatio requires three yield term structures")
    # QuantLib's CompositeZeroYieldStructure requests its underlying zero
    # rates with extrapolate=true, unlike ORE's DiscountRatioModifiedCurve.
    # Restrict this implementation to dependency curves already permitting
    # extrapolation; forcing a finite source curve past its horizon would
    # change ORE's range-check semantics.
    if any(not curve.allowsExtrapolation() for curve in curves):
        raise ValueError("DiscountRatio requires extrapolating source curves")
    return curves


def compose_discount_spread(
    source: ql.YieldTermStructure, spread: ql.YieldTermStructure,
) -> ql.YieldTermStructure:
    """Evaluate source and log-linear discount ratios on the same clock."""
    if (source.referenceDate() != spread.referenceDate()
            or source.dayCounter().name() != spread.dayCounter().name()):
        raise ValueError("discount spread requires aligned source and spread clocks")
    if not source.allowsExtrapolation() or not spread.allowsExtrapolation():
        raise ValueError("discount spread requires extrapolating source and spread curves")
    result = ql.CompositeZeroYieldStructure(
        ql.YieldTermStructureHandle(source), ql.YieldTermStructureHandle(spread),
        add, ql.Continuous, ql.NoFrequency)
    result.enableExtrapolation()
    return result


def build_discount_ratio_curve(
    base_curve: ql.YieldTermStructure,
    numerator_curve: ql.YieldTermStructure,
    denominator_curve: ql.YieldTermStructure,
) -> ql.YieldTermStructure:
    """Compose the ORE ratio in the base curve's numeric time coordinate.

    ORE inherits the base reference date/calendar/day counter and evaluates
    all three discounts at one numeric time. A continuous-zero composition
    is the same identity, without resampling onto dated nodes (mixed-clock
    source knots generally do not fall on integral base-clock calendar days).
    The QuantLib composite preserves the original live source interpolation.
    Roundoff from the log/exp conversion is at floating-point precision.
    QuantLib's composite maxDate inspector retains the base horizon rather
    than ORE's Date::maxDate; enabled extrapolation preserves the numeric
    evaluation domain. No consumer may infer a persisted node grid from it.
    """
    base, numerator, denominator = _discount_ratio_dependencies(
        base_curve, numerator_curve, denominator_curve)
    summed = ql.CompositeZeroYieldStructure(
        ql.YieldTermStructureHandle(base),
        ql.YieldTermStructureHandle(numerator), add,
        ql.Continuous, ql.NoFrequency)
    def subtract_checked(total: float, denominator_rate: float) -> float:
        # Handles stay live in QuantLib. Reject a later source range-policy
        # change rather than silently inheriting the composite's forced
        # extrapolation. This callback is used through C++ pricing handles
        # as well as direct Python date/time queries.
        _discount_ratio_dependencies(base, numerator, denominator)
        result = total - denominator_rate
        if not isfinite(result):
            raise ValueError("DiscountRatio combined zero rate is nonfinite")
        return result

    ratio = ql.CompositeZeroYieldStructure(
        ql.YieldTermStructureHandle(summed),
        ql.YieldTermStructureHandle(denominator), subtract_checked,
        ql.Continuous, ql.NoFrequency)
    ratio.enableExtrapolation()
    return ratio


def freeze_aligned_loglinear_discount_ratio(
    base_curve: ql.YieldTermStructure,
    numerator_curve: ql.YieldTermStructure,
    denominator_curve: ql.YieldTermStructure,
) -> ql.DiscountCurve:
    """Freeze an already-resolved, jump-free aligned log-linear source recipe.

    This narrowly scoped worker transport is only for builders that own
    jump-free log-linear curves. Every native source knot must map exactly
    to its base-clock date; otherwise a dated log-linear snapshot would
    erase interpolation breakpoints. Use live composition for other cases.
    """
    curves = _discount_ratio_dependencies(
        base_curve, numerator_curve, denominator_curve)
    asof = base_curve.referenceDate()
    dates = {asof}
    for curve in curves:
        receipt = getattr(curve, "_ingot_owned_discount_nodes", None)
        if (type(curve) is not ql.DiscountCurve
                or not isinstance(receipt, DiscountCurveNodes)
                or receipt != DiscountCurveNodes.from_quantlib(curve.dates(), curve.discounts())):
            raise ValueError("DiscountRatio frozen transport requires owned jump-free log-linear discount nodes")
        if (curve.referenceDate() != asof
                or curve.dayCounter().name() != base_curve.dayCounter().name()):
            raise ValueError("DiscountRatio frozen transport requires aligned source clocks")
        knots = tuple(curve.dates())
        times = tuple(curve.times())
        if not knots or len(knots) != len(times) or any(
            time != base_curve.timeFromReference(day)
            for day, time in zip(knots, times)
        ):
            raise ValueError("DiscountRatio numeric knots do not map exactly to base dates")
        dates.update(knots)

    ordered_dates = sorted(dates)
    values = []
    for day in ordered_dates:
        t = base_curve.timeFromReference(day)
        d, n, q = (curve.discount(t) for curve in curves)
        values.append(d * n / q)
    result = ql.DiscountCurve(ordered_dates, values, base_curve.dayCounter(),
                              base_curve.calendar())
    result.enableExtrapolation()
    result._ingot_owned_discount_nodes = DiscountCurveNodes.from_quantlib(
        ordered_dates, values)
    return result


__all__ = [
    "DiscountCurveNodes", "build_discount_ratio_curve", "compose_discount_spread",
    "freeze_aligned_loglinear_discount_ratio",
]
