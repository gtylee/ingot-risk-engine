"""Sample a selected source curve onto a configured scenario market grid."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from datetime import date
from hashlib import sha256

import QuantLib as ql
import numpy as np


_ORE_SCENARIO_DISCOUNT_FLOOR = 1e-5


@dataclass(frozen=True, slots=True)
class MovingDiscountGeometry:
    """ScenarioSimMarket's fixed as-of interpolation axis for one curve clock.

    Only reference date and node quotes move. Keep this geometry scoped to the
    selected market; never share a mutable QuantLib curve across runs.
    """

    asof: date
    day_counter: ql.DayCounter
    times: np.ndarray
    _fixed_basis: bool = field(default=False, init=False, compare=False, repr=False)
    _weights: dict[tuple[date, date, bool] | tuple[int, bool], tuple[int, int, float]] | None = field(default=None, init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        times = np.array(self.times, dtype=float, copy=True)
        if (times.ndim != 1 or len(times) < 2 or times[0] != 0.0
                or not np.isfinite(times).all() or np.any(np.diff(times) <= 0.0)):
            raise ValueError("moving curve tenor coordinates must strictly increase")
        object.__setattr__(self, "times", np.frombuffer(times.tobytes(), dtype=float))
        # Cache only immutable calendar-independent day counts, never dates
        # from mutable Business252 calendars or custom counters.
        if type(self.day_counter) is ql.DayCounter and self.day_counter.name() in (
                "Actual/360", "Actual/365 (Fixed)", "Actual/Actual (ISDA)"):
            object.__setattr__(self, "_weights", {})
            object.__setattr__(self, "_fixed_basis", self.day_counter.name() in (
                "Actual/360", "Actual/365 (Fixed)"))

    def _bracket(self, valuation_date: date, maturity_date: date,
                 allow_extrapolation: bool) -> tuple[int, int, float]:
        if maturity_date < valuation_date or valuation_date < self.asof:
            raise ValueError("moving curve maturity must not precede its valuation date")
        # Fixed-denominator Actual counters depend only on elapsed days.
        # Keep date keys for ISDA, custom clocks and out-of-range QL dates.
        if (self._fixed_basis and type(valuation_date) is type(maturity_date) is date
                and 1901 <= valuation_date.year and maturity_date.year <= 2199):
            key = (maturity_date - valuation_date).days, allow_extrapolation
        else:
            key = valuation_date, maturity_date, allow_extrapolation
        weights = self._weights
        entry = None if weights is None else weights.get(key)
        if entry is None:
            times = self.times
            target = float(self.day_counter.yearFraction(
                ql.Date(valuation_date.day, valuation_date.month, valuation_date.year),
                ql.Date(maturity_date.day, maturity_date.month, maturity_date.year)))
            if not np.isfinite(target) or target < 0.0:
                raise ValueError("moving curve tenor coordinates must strictly increase")
            if target > times[-1] and not allow_extrapolation:
                raise ValueError("moving curve maturity is beyond its configured tenor horizon")
            if target >= times[-1]:
                left, right = len(times) - 2, len(times) - 1
            else:
                right = bisect_right(times, target)
                left = max(0, right - 1)
            weight = (target - times[left]) / (times[right] - times[left])
            if weights is not None and len(weights) < 2048:
                weights[key] = left, right, weight
        else:
            left, right, weight = entry
        return left, right, weight

    def prepare(self, node_discounts: np.ndarray) -> PreparedMovingDiscounts:
        """Validate and log immutable path nodes once, not on every lookup."""
        values = np.asarray(node_discounts, dtype=float)
        if (values.ndim != 2 or values.shape[1] != len(self.times)
                or not np.isfinite(values).all() or (values <= 0.0).any()
                or (np.abs(values[:, 0] - 1.0) > 1e-14).any()):
            raise ValueError("moving curve nodes must be a positive path-by-tenor discount matrix")
        logs = np.log(values)
        logs.setflags(write=False)
        return PreparedMovingDiscounts(self, logs)


@dataclass(frozen=True, slots=True)
class PreparedMovingDiscounts:
    """Validated log nodes belonging to one scenario row and curve geometry."""

    geometry: MovingDiscountGeometry
    log_discounts: np.ndarray

    def discount(self, valuation_date: date, maturity_date: date, *,
                 allow_extrapolation: bool) -> np.ndarray:
        left, right, weight = self.geometry._bracket(
            valuation_date, maturity_date, allow_extrapolation)
        log_discounts = self.log_discounts
        result = np.exp(log_discounts[:, left]
                        + weight * (log_discounts[:, right] - log_discounts[:, left]))
        if not np.isfinite(result).all() or (result <= 0.0).any():
            raise ValueError("moving curve interpolation produced invalid discounts")
        result.setflags(write=False)
        return result


@dataclass(frozen=True, slots=True)
class ScenarioCurveGrid:
    """Source-tenor discount nodes used by ORE's ScenarioSimMarket.

    This is separate from the full calibrated term structure: ORE samples the
    selected curve at configured tenors, then prices against a reconstructed
    curve using the configured interpolation and extrapolation methods.
    """

    tenors: tuple[str, ...]
    interpolation: str
    extrapolation: str
    source_sha256: str

    def __post_init__(self) -> None:
        tenors = tuple(str(value).strip().upper() for value in self.tenors)
        if (not tenors or len(tenors) != len(set(tenors))
                or any(not value for value in tenors)
                or self.interpolation != "LogLinear"
                or self.extrapolation != "FlatFwd"
                or len(self.source_sha256) != 64
                or any(char not in "0123456789abcdef" for char in self.source_sha256)):
            raise ValueError("scenario curve grid requires supported source tenors and policies")
        periods = tuple(ql.Period(value) for value in tenors)
        if any(period.length() <= 0 for period in periods):
            raise ValueError("scenario curve grid tenors must be positive")
        object.__setattr__(self, "tenors", tenors)

    @property
    def digest(self) -> str:
        return sha256(repr((self.tenors, self.interpolation, self.extrapolation,
                            self.source_sha256,
                            _ORE_SCENARIO_DISCOUNT_FLOOR)).encode("utf-8")).hexdigest()

    def apply_moving_discount_floor(self, node_discounts: np.ndarray) -> np.ndarray:
        """Apply the pinned CrossAssetModelScenarioGenerator node floor.

        ORE applies ``max(discount, 0.00001)`` to each generated curve tenor
        before ScenarioSimMarket reconstructs the pathwise curve.
        """
        values = np.asarray(node_discounts, dtype=float)
        if values.ndim != 2 or not np.isfinite(values).all() or (values < 0.0).any():
            raise ValueError("moving curve nodes must be finite non-negative discounts")
        result = np.maximum(values, _ORE_SCENARIO_DISCOUNT_FLOOR)
        result.setflags(write=False)
        return result

    def node_dates(self, asof: date) -> tuple[date, ...]:
        """Return the moving curve's valuation date and configured tenor dates."""
        ql_asof = ql.Date(asof.day, asof.month, asof.year)
        dates = (ql_asof, *(ql_asof + ql.Period(token) for token in self.tenors))
        if any(right <= left for left, right in zip(dates, dates[1:])):
            raise ValueError("scenario market grid tenor dates must strictly increase")
        return tuple(date(item.year(), item.month(), item.dayOfMonth()) for item in dates)

    def moving_geometry(self, asof: date, day_counter: ql.DayCounter) -> MovingDiscountGeometry:
        """Resolve the original interpolation knots using the selected curve clock."""
        ql_dates = tuple(ql.Date(day.day, day.month, day.year)
                         for day in self.node_dates(asof))
        times = np.asarray([float(day_counter.yearFraction(ql_dates[0], item))
                            for item in ql_dates], dtype=float)
        return MovingDiscountGeometry(asof, day_counter, times)

    def interpolate_moving_discounts(
        self,
        valuation_date: date,
        maturity_date: date,
        node_discounts: np.ndarray,
        day_counter: ql.DayCounter,
        *,
        asof: date,
        allow_extrapolation: bool,
    ) -> np.ndarray:
        """One-off interpolation; bulk path valuation reuses prepared geometry.

        ORE creates its interpolation-time vector once at initial as-of;
        moving tenor dates generate the nodes but do not move the knots.
        """
        self.node_dates(valuation_date)  # retain moving-tenor ordering validation
        geometry = self.moving_geometry(asof, day_counter)
        return geometry.prepare(node_discounts).discount(
            valuation_date, maturity_date, allow_extrapolation=allow_extrapolation)

    def sample(self, curve: ql.YieldTermStructure, asof: date) -> ql.YieldTermStructure:
        """Return the log-linear curve reconstructed from ORE's sampled nodes."""
        if curve.referenceDate() != ql.Date(asof.day, asof.month, asof.year):
            raise ValueError("scenario grid and selected source curve reference dates differ")
        extrapolate = bool(curve.allowsExtrapolation())
        dates = [ql.Date(asof.day, asof.month, asof.year)]
        dates.extend(dates[0] + ql.Period(token) for token in self.tenors)
        if any(right <= left for left, right in zip(dates, dates[1:])):
            raise ValueError("scenario market grid tenor dates must strictly increase")
        discounts = [1.0]
        for value_date in dates[1:]:
            if value_date > curve.maxDate() and not extrapolate:
                raise ValueError("selected source curve does not cover a configured scenario tenor")
            discounts.append(float(curve.discount(value_date, extrapolate)))
        if any(not (value > 0.0) for value in discounts):
            raise ValueError("scenario market curve nodes must be positive")
        result = ql.DiscountCurve(dates, discounts, curve.dayCounter())
        if extrapolate:
            result.enableExtrapolation()
        return result


__all__ = ["ScenarioCurveGrid"]
