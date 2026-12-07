"""Generic QuantLib-backed hazard and log-linear survival term structures."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import date, datetime
from math import exp, isfinite, log

import QuantLib as ql


def _qdate(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)


def _date(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def build_hazard_rate_curve(
    asof: date,
    node_dates: tuple[date, ...],
    hazard_rates: tuple[float, ...],
    counter: ql.DayCounter,
    *,
    extrapolate: bool,
) -> ql.DefaultProbabilityTermStructure:
    """Build an explicit-date backward-flat hazard curve from resolved inputs."""
    dates = tuple(node_dates)
    rates = tuple(float(value) for value in hazard_rates)
    if (isinstance(asof, datetime) or not isinstance(asof, date)
            or not dates or dates[0] != asof or len(dates) != len(rates)
            or any(isinstance(value, datetime) or not isinstance(value, date) for value in dates)
            or any(left >= right for left, right in zip(dates, dates[1:]))
            or any(not isfinite(value) for value in rates)
            or not isinstance(extrapolate, bool) or counter is None):
        raise ValueError("explicit hazard dates, rates and curve conventions are required")
    curve = ql.HazardRateCurve(
        [_qdate(value) for value in dates], list(rates), counter,
        ql.NullCalendar(), ql.BackwardFlat())
    if extrapolate:
        curve.enableExtrapolation()
    return curve


@dataclass(frozen=True, slots=True)
class LogLinearSurvivalCurve:
    """Positive survival nodes interpolated linearly in log probability."""

    asof: date
    pillar_dates: tuple[date, ...]
    pillar_probabilities: tuple[float, ...]
    counter: ql.DayCounter
    extrapolate: bool

    def __post_init__(self) -> None:
        dates = tuple(self.pillar_dates)
        probabilities = tuple(float(value) for value in self.pillar_probabilities)
        if (isinstance(self.asof, datetime) or not isinstance(self.asof, date)
                or not dates or len(dates) != len(probabilities)
                or any(isinstance(day, datetime) or not isinstance(day, date) for day in dates)
                or dates[0] <= self.asof or any(left >= right for left, right in zip(dates, dates[1:]))
                or any(not isfinite(value) or value <= 0 for value in probabilities)
                or any(left < right for left, right in zip((1.0, *probabilities[:-1]), probabilities))
                or self.counter is None or not isinstance(self.extrapolate, bool)):
            raise ValueError("positive increasing survival pillars and explicit curve conventions are required")
        object.__setattr__(self, "pillar_dates", dates)
        object.__setattr__(self, "pillar_probabilities", probabilities)

    def survival(self, dates: tuple[date, ...]) -> tuple[float, ...]:
        """Sample survival probabilities, with configured log-linear extrapolation."""
        nodes = (self.asof,) + self.pillar_dates
        values = (1.0,) + self.pillar_probabilities
        result = []
        for query in dates:
            if isinstance(query, datetime) or not isinstance(query, date) or query < self.asof:
                raise ValueError("survival query must be a calendar date on or after asof")
            if query > nodes[-1] and not self.extrapolate:
                raise ValueError("survival query exceeds configured final pillar")
            if query == self.asof:
                result.append(1.0)
                continue
            right = min(max(bisect_right(nodes, query), 1), len(nodes) - 1)
            left = right - 1
            width = self.counter.yearFraction(_qdate(nodes[left]), _qdate(nodes[right]))
            elapsed = self.counter.yearFraction(_qdate(nodes[left]), _qdate(query))
            if width <= 0:
                raise ValueError("survival pillars have a nonpositive year fraction")
            result.append(exp(log(values[left]) + elapsed / width
                               * (log(values[right]) - log(values[left]))))
        return tuple(result)


def build_loglinear_benchmark_curve(
    asof: date,
    pillar_dates: tuple[date, ...],
    source_curve: ql.YieldTermStructure,
    benchmark_curve: ql.YieldTermStructure,
    recovery: float,
    counter: ql.DayCounter,
    *,
    extrapolate: bool,
) -> LogLinearSurvivalCurve:
    """Derive survival pillars from a source/benchmark discount-curve ratio."""
    if (isinstance(recovery, bool) or not isfinite(float(recovery)) or not 0 <= recovery < 1
            or source_curve is None or benchmark_curve is None):
        raise ValueError("benchmark curves and recovery must be resolved")
    for curve in (source_curve, benchmark_curve):
        if _date(curve.referenceDate()) != asof:
            raise ValueError("benchmark curve reference date must equal asof")
    dates = tuple(pillar_dates)
    probabilities = tuple(
        float(source_curve.discount(_qdate(day), True)
              / benchmark_curve.discount(_qdate(day), True)) ** (1.0 / (1.0 - recovery))
        for day in dates
    )
    return LogLinearSurvivalCurve(asof, dates, probabilities, counter, extrapolate)


__all__ = ["LogLinearSurvivalCurve", "build_hazard_rate_curve", "build_loglinear_benchmark_curve"]
