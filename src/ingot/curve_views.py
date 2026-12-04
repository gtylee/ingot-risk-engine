"""Immutable continuous curve views with explicit clock and provenance."""
from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256
from math import isfinite, log
from typing import Callable


@dataclass(frozen=True, slots=True)
class ContinuousCurveView:
    reference_date: date
    day_counter: str
    interpolation: str
    horizon: float
    provenance: str
    time_from_date: Callable[[date], float]
    _discount_time: Callable[[float], float]

    def __post_init__(self):
        if isinstance(self.reference_date, datetime) or not isinstance(self.reference_date, date):
            raise ValueError("curve reference_date must be a calendar date")
        for name in ("day_counter", "interpolation", "provenance"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"curve {name} must be non-empty")
        horizon = float(self.horizon)
        if not isfinite(horizon) or horizon <= 0:
            raise ValueError("curve horizon must be finite and positive")
        if not callable(self.time_from_date) or not callable(self._discount_time):
            raise ValueError("curve date clock and discount function must be callable")
        object.__setattr__(self, "horizon", horizon)
        if self._date_time(self.reference_date) != 0.0:
            raise ValueError("curve date clock must map reference_date to zero")
        if not abs(self.discount_time(0.0) - 1.0) <= 1e-12:
            raise ValueError("curve must satisfy P(0)=1")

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
        """Return -d(log P)/dt using one-sided limits at horizon endpoints."""
        t = self._time(time)
        if t > self.horizon:
            raise ValueError("forward time must be inside the curve horizon")
        # Use a centered stencil when possible, otherwise a one-sided stencil.
        h = min(1e-5, self.horizon / 4)
        if t == 0.0:
            h = min(h, self.horizon - t)
            derivative = (log(self.discount_time(t + h)) - log(self.discount_time(t))) / h
        elif t == self.horizon:
            h = min(h, t)
            derivative = (log(self.discount_time(t)) - log(self.discount_time(t - h))) / h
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


def curve_fingerprint(curve, dates, times) -> str:
    """Fingerprint curve provenance, metadata, and values at the bound grid."""
    required = ("reference_date", "day_counter", "interpolation", "horizon", "provenance")
    if any(not hasattr(curve, name) for name in required):
        raise ValueError("scenario curves must expose reference date, clock, interpolation, horizon, and provenance")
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
    payload = repr((type(curve).__module__, type(curve).__qualname__, curve.reference_date,
                    curve.day_counter, curve.interpolation, horizon, curve.provenance,
                    dates, times, date_mapping, sampled))
    return sha256(payload.encode("utf-8")).hexdigest()
