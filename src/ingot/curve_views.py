"""Continuous discount curves with explicit date clocks and provenance.

Scenario generation fingerprints the curve metadata and sampled values so a
path set cannot be repriced against a superficially similar but different
curve. ``time_from_date`` is explicit; date queries never infer a day count.
"""
from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256
from math import isfinite, log
from typing import Callable

from ingot.scenario_identity import canonical_day_counter


@dataclass(frozen=True, slots=True)
class ContinuousCurveView:
    """Continuous curve values bound to one reference date, clock and horizon.

    Discount factors are dimensionless and ``P(0)=1`` is validated at
    construction. The instantaneous forward is estimated from ``-log(P)``;
    its endpoint stencils are one-sided and the horizon itself is queryable.
    """
    reference_date: date
    day_counter: str
    interpolation: str
    horizon: float
    provenance: str
    time_from_date: Callable[[date], float]
    _discount_time: Callable[[float], float]
    interpolation_knots: tuple[tuple[float, float], ...] = ()
    extrapolation_policy: str = "bounded"
    forward_discontinuity_dates: tuple[date, ...] = ()

    def __post_init__(self):
        if isinstance(self.reference_date, datetime) or not isinstance(self.reference_date, date):
            raise ValueError("curve reference_date must be a calendar date")
        for name in ("day_counter", "interpolation", "provenance", "extrapolation_policy"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"curve {name} must be non-empty")
        horizon = float(self.horizon)
        if not isfinite(horizon) or horizon <= 0:
            raise ValueError("curve horizon must be finite and positive")
        if not callable(self.time_from_date) or not callable(self._discount_time):
            raise ValueError("curve date clock and discount function must be callable")
        object.__setattr__(self, "horizon", horizon)
        object.__setattr__(self, "day_counter", canonical_day_counter(self.day_counter))
        knots = tuple((float(t), float(df)) for t, df in self.interpolation_knots)
        if any(not isfinite(t) or not isfinite(df) or df <= 0 for t, df in knots):
            raise ValueError("curve interpolation knots must have finite times and positive discounts")
        if any(b[0] <= a[0] for a, b in zip(knots, knots[1:])):
            raise ValueError("curve interpolation knot times must strictly increase")
        if knots and (abs(knots[0][0]) > 1e-14 or abs(knots[0][1] - 1.0) > 1e-12
                      or knots[-1][0] > horizon + 1e-12):
            raise ValueError("curve interpolation knots must begin at P(0)=1 and lie within the horizon")
        object.__setattr__(self, "interpolation_knots", knots)
        discontinuities = tuple(self.forward_discontinuity_dates)
        if (any(isinstance(day, datetime) or not isinstance(day, date)
                or day <= self.reference_date for day in discontinuities)
                or any(b <= a for a, b in zip(discontinuities, discontinuities[1:]))
                or any(self._date_time(day) > horizon for day in discontinuities)):
            raise ValueError("forward discontinuity dates must be ordered inside the curve horizon")
        object.__setattr__(self, "forward_discontinuity_dates", discontinuities)
        if self._date_time(self.reference_date) != 0.0:
            raise ValueError("curve date clock must map reference_date to zero")
        if not abs(self.discount_time(0.0) - 1.0) <= 1e-12:
            raise ValueError("curve must satisfy P(0)=1")
        if any(abs(self.discount_time(time) - discount) > 1e-12 for time, discount in knots):
            raise ValueError("curve discount function must recover every declared interpolation knot")

    def _date_time(self, value_date: date) -> float:
        if isinstance(value_date, datetime) or not isinstance(value_date, date):
            raise ValueError("curve dates must be calendar dates")
        value = float(self.time_from_date(value_date))
        if not isfinite(value):
            raise ValueError("curve date clock must return finite times")
        return value

    def _time(self, t: float) -> float:
        t = float(t)
        if not isfinite(t) or t < 0 or t > self.horizon:
            raise ValueError("curve time is outside its declared horizon")
        return t

    def discount_time(self, time: float) -> float:
        value = float(self._discount_time(self._time(time)))
        if not isfinite(value) or value <= 0:
            raise ValueError("discount factor must be finite and positive")
        return value

    def discount(self, time: float) -> float:
        """Continuous-time simulation and LGM protocol."""
        return self.discount_time(time)

    def discount_date(self, value_date: date) -> float:
        """Return the initial-curve discount to a date on the explicit clock."""
        if isinstance(value_date, datetime) or not isinstance(value_date, date):
            raise ValueError("curve dates must be calendar dates")
        if value_date < self.reference_date:
            raise ValueError("date precedes curve reference date")
        t = self._time(self._date_time(value_date))
        result = self.discount_time(t)
        if value_date == self.reference_date and abs(result - 1.0) > 1e-12:
            raise ValueError("date/time mapping must recover P(0)=1 at reference date")
        return result

    def instantaneous_forward_time(self, time: float) -> float:
        """Estimate ``-d log(P(0,t))/dt`` inside the horizon, including endpoints.

        A centered finite difference is used when the stencil fits. At zero
        and at the horizon the implementation uses a one-sided difference.
        The return value is a decimal annual rate, not an index fixing.
        """
        t = self._time(time)
        if self.forward_discontinuity_dates:
            raise ValueError("continuous instantaneous forwards are unsupported for curves with discrete jumps")
        if t > self.horizon:
            raise ValueError("forward time must be inside the curve horizon")
        # Use a centered stencil away from the boundaries and a second-order
        # one-sided stencil near zero or the declared horizon.
        h = min(1e-5, self.horizon / 4)
        knot = any(abs(t - knot_time) <= 1e-12 for knot_time, _ in self.interpolation_knots[1:])
        if t < h or (knot and t < self.horizon):
            h = min(h, (self.horizon - t) / 2)
            if h <= 0:
                raise ValueError("curve horizon is too short for a forward stencil")
            derivative = (-3 * log(self.discount_time(t))
                          + 4 * log(self.discount_time(t + h))
                          - log(self.discount_time(t + 2 * h))) / (2 * h)
        elif self.horizon - t < h or t == self.horizon:
            h = min(h, t / 2)
            if h <= 0:
                raise ValueError("curve horizon is too short for a backward stencil")
            derivative = (3 * log(self.discount_time(t))
                          - 4 * log(self.discount_time(t - h))
                          + log(self.discount_time(t - 2 * h))) / (2 * h)
        elif t + h <= self.horizon:
            derivative = (log(self.discount_time(t + h)) - log(self.discount_time(t - h))) / (2 * h)
        else:
            h = min(h, t)
            derivative = (log(self.discount_time(t)) - log(self.discount_time(t - h))) / h
        result = -derivative
        if not isfinite(result):
            raise ValueError("instantaneous forward must be finite")
        return result

    def instantaneous_forward(self, time: float) -> float:
        """Alias required by the simulation curve protocol."""
        return self.instantaneous_forward_time(time)

    def instantaneous_forward_date(self, value_date: date) -> float:
        return self.instantaneous_forward_time(self._time(self._date_time(value_date)))


@dataclass(frozen=True, slots=True)
class ModelClockCurveView:
    """A source discount curve on a common ACT/365F simulation clock.

    The source curve retains its own clock and dated interpolation knots. Only
    the time coordinate changes; no discount factor is recalibrated or sampled
    onto the scenario observation grid.
    """
    source: ContinuousCurveView
    dated_knots: tuple[tuple[date, float], ...]
    day_counter: str = "ACT/365F"

    def __post_init__(self):
        if canonical_day_counter(self.day_counter) != "ACT/365F":
            raise ValueError("shared model curve clock must be ACT/365F")
        if self.source.day_counter not in {"ACT/360", "ACT/365F"}:
            raise ValueError("model-clock conversion supports ACT/360 and ACT/365F source curves")
        knots = tuple((d, float(df)) for d, df in self.dated_knots)
        if len(knots) != len(self.source.interpolation_knots):
            raise ValueError("dated source knots must match source interpolation knots")
        for (knot_date, df), (source_time, source_df) in zip(knots, self.source.interpolation_knots):
            if (not isinstance(knot_date, date) or isinstance(knot_date, datetime)
                    or abs(self.source.time_from_date(knot_date) - source_time) > 1e-12
                    or abs(df - source_df) > 1e-12):
                raise ValueError("dated source knot differs from its source-curve clock or discount")
        object.__setattr__(self, "dated_knots", knots)
        object.__setattr__(self, "day_counter", "ACT/365F")
        if abs(self.discount_time(0.0) - 1.0) > 1e-12:
            raise ValueError("model-clock curve must satisfy P(0)=1")

    @property
    def reference_date(self) -> date:
        return self.source.reference_date

    @property
    def source_day_counter(self) -> str:
        return self.source.day_counter

    @property
    def source_identity(self) -> str:
        return self.source.provenance

    @property
    def model_identity(self) -> str:
        payload = repr((self.source_identity, self.day_counter, self.dated_knots,
                        self.source.extrapolation_policy, self.forward_discontinuity_dates))
        return sha256(payload.encode("utf-8")).hexdigest()

    @property
    def provenance(self) -> str:
        return f"model-clock:{self.model_identity}"

    @property
    def interpolation(self) -> str:
        return self.source.interpolation

    @property
    def extrapolation_policy(self) -> str:
        return self.source.extrapolation_policy

    @property
    def forward_discontinuity_dates(self) -> tuple[date, ...]:
        return self.source.forward_discontinuity_dates

    @property
    def _source_per_model_year(self) -> float:
        return 365.0 / 360.0 if self.source.day_counter == "ACT/360" else 1.0

    @property
    def horizon(self) -> float:
        return self.source.horizon / self._source_per_model_year

    @property
    def interpolation_knots(self) -> tuple[tuple[float, float], ...]:
        return tuple((self.time_from_date(knot_date), df) for knot_date, df in self.dated_knots)

    def time_from_date(self, value_date: date) -> float:
        if not isinstance(value_date, date) or isinstance(value_date, datetime):
            raise ValueError("model-clock query requires a calendar date")
        if value_date < self.reference_date:
            raise ValueError("model-clock date precedes the source reference date")
        return (value_date - self.reference_date).days / 365.0

    def discount_time(self, time: float) -> float:
        time = float(time)
        if not isfinite(time) or time < 0 or time > self.horizon:
            raise ValueError("model-clock time exceeds the source curve horizon")
        return self.source.discount_time(time * self._source_per_model_year)

    def discount(self, time: float) -> float:
        return self.discount_time(time)

    def discount_date(self, value_date: date) -> float:
        self.time_from_date(value_date)
        return self.source.discount_date(value_date)

    def instantaneous_forward_time(self, time: float) -> float:
        time = float(time)
        if not isfinite(time) or time < 0 or time > self.horizon:
            raise ValueError("model-clock forward time exceeds the source curve horizon")
        return (self._source_per_model_year
                * self.source.instantaneous_forward_time(time * self._source_per_model_year))

    def instantaneous_forward(self, time: float) -> float:
        return self.instantaneous_forward_time(time)

    def instantaneous_forward_date(self, value_date: date) -> float:
        return self.instantaneous_forward_time(self.time_from_date(value_date))


def curve_fingerprint(curve, dates, times) -> str:
    """Bind scenario paths to curve provenance, metadata, clock and grid values.

    The digest includes the curve class, explicit date mapping where present,
    and sampled discount/forward values. It detects changed market state at
    the paths' bound grid; it is not a global identity for all possible curve
    queries.
    """
    required = ("reference_date", "day_counter", "interpolation", "horizon", "provenance",
                "extrapolation_policy")
    if any(not hasattr(curve, name) for name in required):
        raise ValueError("scenario curves must expose reference date, clock, interpolation, horizon, extrapolation, and provenance")
    if not isinstance(curve.provenance, str) or not curve.provenance.strip():
        raise ValueError("scenario curve provenance must be non-empty")
    if not isinstance(curve.day_counter, str) or not curve.day_counter.strip():
        raise ValueError("scenario curve day_counter must be non-empty")
    if not isinstance(curve.interpolation, str) or not curve.interpolation.strip():
        raise ValueError("scenario curve interpolation must be non-empty")
    horizon = float(curve.horizon)
    if not isfinite(horizon) or horizon <= 0:
        raise ValueError("scenario curve horizon must be finite and positive")
    times = tuple(float(t) for t in times)
    dates = tuple(dates)
    if len(times) != len(dates):
        raise ValueError("scenario date and model-time grids must have equal length")
    if curve.reference_date != dates[0] or abs(float(curve.discount(0.0)) - 1.0) > 1e-12:
        raise ValueError("scenario curve reference date and P(0)=1 must match the simulation grid")
    if times[-1] > horizon:
        raise ValueError("scenario grid exceeds the curve horizon")
    date_mapping = None
    if hasattr(curve, "time_from_date"):
        date_mapping = tuple(float(curve.time_from_date(d)) for d in dates)
        if any(not isfinite(t) for t in date_mapping):
            raise ValueError("curve date mapping must be finite on the scenario grid")
        if date_mapping[0] != 0.0 or any(b <= a for a, b in zip(date_mapping, date_mapping[1:])):
            raise ValueError("curve date mapping must start at zero and increase on the scenario grid")
        if any(t < 0 or t > horizon for t in date_mapping):
            raise ValueError("scenario dates exceed the curve date-mapping horizon")
        if any(abs(mapped - model_time) > 1e-12 for mapped, model_time in zip(date_mapping, times)):
            raise ValueError("curve date-to-time mapping differs from the scenario model-time grid")
    sampled = tuple((t, float(curve.discount(t)), float(curve.instantaneous_forward(t))) for t in times)
    if any(not isfinite(df) or df <= 0 or not isfinite(fwd) for _, df, fwd in sampled):
        raise ValueError("scenario curve values must be finite with positive discount factors")
    knots = tuple(getattr(curve, "interpolation_knots", ()))
    payload = repr((type(curve).__module__, type(curve).__qualname__, curve.reference_date,
                    curve.day_counter, curve.interpolation, horizon, curve.provenance,
                    curve.extrapolation_policy, knots, dates, times, date_mapping, sampled))
    return sha256(payload.encode("utf-8")).hexdigest()
