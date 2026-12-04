"""Immutable continuous curve views with explicit clock and provenance."""
from dataclasses import dataclass
from datetime import date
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
        """Continuous-time protocol used by the LGM bond and numeraire formulas."""
        return self.discount_time(time)

    def discount_date(self, value_date: date) -> float:
        if value_date < self.reference_date:
            raise ValueError("date precedes curve reference date")
        t = self._time(self.time_from_date(value_date))
        result = self.discount_time(t)
        if value_date == self.reference_date and abs(result - 1.0) > 1e-12:
            raise ValueError("date/time mapping must recover P(0)=1 at reference date")
        return result

    def instantaneous_forward_time(self, time: float) -> float:
        t = self._time(time)
        if t >= self.horizon:
            raise ValueError("forward time must be inside the curve horizon")
        h = min(1e-5, max((self.horizon - t) * .25, 1e-8))
        if t < h:
            derivative = (log(self.discount_time(t+h))-log(self.discount_time(t)))/h
        else:
            derivative = (log(self.discount_time(t+h))-log(self.discount_time(t-h)))/(2*h)
        return -derivative

    def instantaneous_forward_date(self, value_date: date) -> float:
        return self.instantaneous_forward_time(self._time(self.time_from_date(value_date)))
