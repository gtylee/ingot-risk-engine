"""Backend-neutral log-linear discount interpolation on resolved coordinates."""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from datetime import date
from math import isfinite, log
from collections.abc import Sequence

from ingot.numerical.backend import NumericalBackend
from ingot.cashflows.amounts import simple_forward_from_discounts
from ingot.domain.curve_identity import dated_curve_source_identity


@dataclass(frozen=True, slots=True)
class LogDiscountPoint:
    """Two physical log-DF nodes and a frozen date interpolation weight.

    Node zero is the common constant log P(0)=0; subsequent positions identify
    ordered physical risk leaves. Extrapolation, when explicitly selected by
    the curve compiler, uses the last interval with weight greater than one.
    """

    left: int
    right: int
    weight: float

    def __post_init__(self) -> None:
        if (type(self.left) is not int or type(self.right) is not int
                or self.left < 0 or self.right < self.left
                or isinstance(self.weight, bool) or not isfinite(self.weight) or self.weight < 0
                or (self.left == self.right and self.weight != 0)):
            raise ValueError("invalid resolved log-discount interpolation point")


ASOF_POINT = LogDiscountPoint(0, 0, 0.0)


@dataclass(frozen=True, slots=True)
class PhysicalCurveNodes:
    """Authenticated pure-data physical curve snapshot and ordered node map."""

    curve_id: str
    currency: str
    day_count: str
    knots: tuple[tuple[date, float], ...]
    positions: tuple[int, ...]
    extrapolate: bool
    provenance: str

    def __post_init__(self) -> None:
        knots = tuple((day, float(df)) for day, df in self.knots)
        positions = tuple(self.positions)
        if (any(not isinstance(x, str) or not x.strip() for x in (self.curve_id, self.currency, self.provenance))
                or self.day_count not in {"A360", "A365F"}
                or type(self.extrapolate) is not bool or len(knots) < 2
                or len(positions) != len(knots) or positions[0] != 0
                or any(type(p) is not int or p < 0 for p in positions)
                or any(b <= a for a, b in zip(positions, positions[1:]))
                or any(type(day) is not date or not isfinite(df) or df <= 0 for day, df in knots)
                or any(b[0] <= a[0] for a, b in zip(knots, knots[1:]))
                or knots[0][1] != 1.0):
            raise ValueError("invalid physical dated curve snapshot")
        object.__setattr__(self, "knots", knots)
        object.__setattr__(self, "positions", positions)

    @property
    def source_identity(self) -> str:
        return dated_curve_source_identity(
            self.curve_id, self.currency, self.day_count, "LogLinearDiscount",
            self.extrapolate, self.provenance, self.knots)

    @property
    def times(self) -> tuple[float, ...]:
        # Native DatedCurve supports precisely these linear calendar-day clocks.
        denominator = 360.0 if self.day_count == "A360" else 365.0
        return tuple((day - self.knots[0][0]).days / denominator for day, _ in self.knots[1:])

    @property
    def zero_rates(self) -> tuple[float, ...]:
        return tuple(-log(df) / t for (_, df), t in zip(self.knots[1:], self.times, strict=True))

    def point(self, day: date) -> LogDiscountPoint:
        dates = tuple(d for d, _ in self.knots)
        if type(day) is not date or day < dates[0] or (day > dates[-1] and not self.extrapolate):
            raise ValueError(f"cashflow date {day} outside selected curve {self.curve_id!r}")
        upper = bisect_left(dates, day)
        if upper < len(dates) and dates[upper] == day:
            position = self.positions[upper]
            return LogDiscountPoint(position, position, 0.0)
        upper = min(upper, len(dates) - 1)
        lower = upper - 1
        weight = (day - dates[lower]).days / (dates[upper] - dates[lower]).days
        return LogDiscountPoint(self.positions[lower], self.positions[upper], weight)


def log_discount_nodes(zero_rates, times: Sequence[float], backend: NumericalBackend):
    """One graph-preserving map z -> log P, with the constant asof node."""
    backend.validate(zero_rates)
    times = tuple(times)
    if zero_rates.shape != (len(times),) or any(not isfinite(t) or t <= 0 for t in times):
        raise ValueError("zero-rate vector must match positive physical node clocks")
    return backend.concatenate((backend.array((0.0,)), -backend.array(times) * zero_rates))


def interpolate_discounts(log_nodes, points: Sequence[LogDiscountPoint],
                          backend: NumericalBackend):
    """Evaluate the same vectorized interpolation with either backend."""
    points = tuple(points)
    if any(p.right >= len(log_nodes) for p in points):
        raise ValueError("interpolation point exceeds physical node axis")
    left = backend.gather(log_nodes, tuple(p.left for p in points))
    right = backend.gather(log_nodes, tuple(p.right for p in points))
    weight = backend.array(tuple(p.weight for p in points))
    result = backend.exp(left + weight * (right - left))
    backend.validate_positive(result)
    return result


def simple_forward_rates(log_nodes, start_points: Sequence[LogDiscountPoint],
                         end_points: Sequence[LogDiscountPoint], index_accruals: Sequence[float],
                         backend: NumericalBackend):
    """Named-index simple forward rates on already-resolved projection periods."""
    start_points, end_points, accruals = tuple(start_points), tuple(end_points), tuple(index_accruals)
    if (len(start_points) != len(end_points) or len(start_points) != len(accruals)
            or any(not isfinite(t) or t <= 0 for t in accruals)):
        raise ValueError("forward points and positive index accruals must align")
    start = interpolate_discounts(log_nodes, start_points, backend)
    end = interpolate_discounts(log_nodes, end_points, backend)
    result = simple_forward_from_discounts(start, end, backend.array(accruals))
    backend.validate(result)
    return result
