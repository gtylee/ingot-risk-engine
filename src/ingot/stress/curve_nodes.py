"""Stress on resolved discount curve nodes and oriented FX spots."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from math import exp, isfinite, log
from typing import Sequence


@dataclass(frozen=True, slots=True)
class CurveNodeShock:
    """Zero-rate shocks on the selected curve clock, in decimal units."""

    times: tuple[float, ...]
    sizes: tuple[float, ...]
    relative: bool

    def __post_init__(self) -> None:
        if (not self.times or len(self.times) != len(self.sizes)
                or any(not isfinite(t) or t <= 0 for t in self.times)
                or any(a >= b for a, b in zip(self.times, self.times[1:]))
                or not all(isfinite(s) for s in self.sizes)):
            raise ValueError("curve-node stress requires increasing positive times and finite shocks")

    def _shift_at(self, time: float) -> float:
        j = bisect_right(self.times, time)
        if j == 0:
            return self.sizes[0]
        if j == len(self.times):
            return self.sizes[-1]
        left, right = self.times[j - 1], self.times[j]
        weight = (time - left) / (right - left)
        return self.sizes[j - 1] * (1 - weight) + self.sizes[j] * weight

    def apply(self, times: Sequence[float], discounts: Sequence[float]) -> tuple[float, ...]:
        """Shift continuous zero yields and return discounts on the original grid."""
        result = []
        for time, discount in zip(times, discounts, strict=True):
            if not (isfinite(time) and time > 0 and isfinite(discount) and discount > 0):
                raise ValueError("curve-node stress requires finite positive grid times and discounts")
            zero = -log(discount) / time
            shift = self._shift_at(time)
            try:
                stressed = exp(-(zero + shift * (zero if self.relative else 1.0)) * time)
            except OverflowError as exc:
                raise ValueError("curve-node stress must leave discounts positive and finite") from exc
            if stressed <= 0 or not isfinite(stressed):
                raise ValueError("curve-node stress must leave discounts positive and finite")
            result.append(stressed)
        return tuple(result)


@dataclass(frozen=True, slots=True)
class FxSpotShock:
    """Shock a spot quoted in units of the second currency per first."""

    size: float
    relative: bool

    def apply(self, spot: float) -> float:
        result = spot * (1 + self.size) if self.relative else spot + self.size
        if not (isfinite(spot) and spot > 0 and isfinite(result) and result > 0):
            raise ValueError("FX stress requires positive finite base and stressed spots")
        return result
