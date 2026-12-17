"""Small deterministic scalar solvers used by market bootstrap kernels."""
from __future__ import annotations

from math import exp, isfinite, log
from typing import Callable

import QuantLib as ql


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


def solve_discount_pillar_ore_style(
    function: Callable[[float], float], dates: list[ql.Date], discounts: list[float],
    maturity: ql.Date, *, accuracy: float = 1e-12,
) -> tuple[float, float]:
    """Solve the next LogLinear Discount node with ORE's first-pass rules.

    These are the pinned QuantLib ``Discount`` trait initial guess and
    +/-100% continuous-rate bounds, followed by ORE's first-pass Brent solve.
    ``function`` is evaluated in discount-factor space.
    """
    if (not callable(function) or not dates or len(dates) != len(discounts)
            or maturity <= dates[-1] or not isfinite(accuracy) or accuracy <= 0
            or any(not isfinite(value) or value <= 0 for value in discounts)):
        raise ValueError("ORE-style discount pillar inputs are invalid")
    dc = ql.Actual365Fixed()
    t_next = dc.yearFraction(dates[0], maturity)
    if len(dates) == 1:
        guess = 1.0 / (1.0 + 0.05 * t_next)
    else:
        t_prev = dc.yearFraction(dates[0], dates[-1])
        if t_prev <= 0.0:
            raise ValueError("ORE-style discount pillar has an invalid prior time")
        zero_rate = -log(discounts[-1]) / t_prev
        guess = exp(-zero_rate * t_next)
    dt = t_next - dc.yearFraction(dates[0], dates[-1])
    lower = discounts[-1] * exp(-dt)
    upper = discounts[-1] * exp(dt)
    if guess >= upper:
        guess = upper - (upper - lower) / 5.0
    elif guess <= lower:
        guess = lower + (upper - lower) / 5.0
    solver = ql.Brent()
    solver.setMaxEvaluations(100)
    root = float(solver.solve(function, accuracy, guess, lower, upper))
    residual = float(function(root))
    if not isfinite(root) or root <= 0 or not isfinite(residual):
        raise ValueError("ORE-style discount pillar returned an invalid root")
    return root, residual


__all__ = ["solve_bisection", "solve_discount_pillar_ore_style"]
