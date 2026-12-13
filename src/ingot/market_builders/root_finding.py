"""Small deterministic scalar solvers used by market bootstrap kernels."""
from __future__ import annotations

from math import isfinite
from typing import Callable


def solve_bisection(
    function: Callable[[float], float],
    lower: float,
    upper: float,
    *,
    iterations: int,
) -> tuple[float, float]:
    """Solve a bracketed scalar equation and return ``(root, residual)``."""
    if (not callable(function) or not isfinite(lower) or not isfinite(upper)
            or lower >= upper or type(iterations) is not int or iterations < 1):
        raise ValueError("bisection inputs are invalid")
    low_value, high_value = float(function(lower)), float(function(upper))
    if not isfinite(low_value) or not isfinite(high_value):
        raise ValueError("bisection function returned a non-finite value")
    if low_value * high_value > 0.0:
        raise ValueError("bisection root is not bracketed")
    low, high = lower, upper
    for _ in range(iterations):
        middle = (low + high) / 2.0
        # Once rounding maps the midpoint to an endpoint, another iteration
        # cannot narrow this floating-point bracket. The final residual check
        # below still runs, and caller acceptance thresholds are unchanged.
        # Preserve zero midpoints: their represented sign can affect callers
        # with sign-sensitive objectives even when the bracket no longer narrows.
        if middle != 0.0 and (middle == low or middle == high):
            break
        middle_value = float(function(middle))
        if not isfinite(middle_value):
            raise ValueError("bisection function returned a non-finite value")
        if middle_value * low_value <= 0.0:
            high, high_value = middle, middle_value
        else:
            low, low_value = middle, middle_value
    root = (low + high) / 2.0
    residual = float(function(root))
    if not isfinite(residual):
        raise ValueError("bisection function returned a non-finite residual")
    return root, residual


__all__ = ["solve_bisection"]
