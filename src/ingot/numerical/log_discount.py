"""Backend-neutral log-linear discount interpolation on resolved coordinates."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from collections.abc import Sequence

from ingot.numerical.backend import NumericalBackend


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
                or not isfinite(self.weight) or self.weight < 0
                or (self.left == self.right and self.weight != 0)):
            raise ValueError("invalid resolved log-discount interpolation point")


ASOF_POINT = LogDiscountPoint(0, 0, 0.0)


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
