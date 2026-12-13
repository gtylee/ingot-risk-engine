"""Numerical policy of the ORE proRata LGM calibration helper."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite

import QuantLib as ql


@dataclass(frozen=True, slots=True)
class OreExerciseBoundaryPolicy:
    """The selected source's first alpha seed and relative bootstrap gate."""

    initial_alpha: float
    bootstrap_tolerance: float

    def __post_init__(self) -> None:
        if not isfinite(self.initial_alpha) or self.initial_alpha <= 0:
            raise ValueError("ORE calibration requires a finite positive source alpha seed")
        if not isfinite(self.bootstrap_tolerance) or self.bootstrap_tolerance <= 0:
            raise ValueError("ORE calibration requires a finite positive source bootstrap tolerance")


class _BoundaryUnavailable(ArithmeticError):
    """A trial alpha cannot be priced with the selected exercise policy."""


def ore_exercise_boundary(signed_swap: Callable[[float], float]) -> float:
    """Match QuantExt's AnalyticLgmSwaptionEngine exercise-root search."""
    solver = ql.Brent()
    try:
        return solver.solve(signed_swap, 1e-6, 0.0, 0.01)
    except (OverflowError, RuntimeError) as error:
        if not _is_search_failure(error):
            raise

    # Reproduce the native Solver1D guess/step overload, not a fixed bracket.
    for width in (3.0, 10.0):
        try:
            seed = ql.Bisection().solve(signed_swap, 1e-2, -width, width)
            return solver.solve(signed_swap, 1e-6, seed, 0.01)
        except (OverflowError, RuntimeError) as error:
            if not _is_search_failure(error):
                raise
    raise _BoundaryUnavailable("ORE exercise boundary could not be found")


def _is_search_failure(error: OverflowError | RuntimeError) -> bool:
    return isinstance(error, OverflowError) or any(
        text in str(error).casefold() for text in (
            "unable to bracket root", "root not bracketed",
            "maximum number of function evaluations",
        )
    )


def solve_ore_calibration_alpha(
    price: Callable[[float], float], *, market_premium: float,
    policy: OreExerciseBoundaryPolicy, max_alpha: float, bracket_steps: int,
) -> float:
    """Solve the positive helper premium without changing the pricing policy."""
    if not isfinite(market_premium) or market_premium <= 0:
        raise ValueError("ORE relative-price bootstrap requires a finite positive market premium")

    def observe(alpha: float) -> float | None:
        try:
            result = price(alpha)
        except _BoundaryUnavailable:
            return None
        if not isfinite(result):
            raise ArithmeticError("nonfinite ORE calibration helper price")
        return result - market_premium

    low = 0.0
    f_low = observe(low)
    if f_low is None or f_low > 0:
        raise ValueError("ORE calibration target is below the zero-increment model value")
    if f_low == 0:
        return low

    # The source seed sets the first probe, not an alpha bound. A too-large
    # trial of the SAME helper may fail to find an exercise root; shrink or
    # maintain that trial as a ceiling. Never switch to another price formula.
    high = min(max_alpha, max(2.0 * min(policy.initial_alpha, max_alpha / 2.0),
                              max_alpha / 1024.0))
    ceiling = None
    f_high = observe(high)
    for _ in range(64):
        if f_high is not None:
            break
        ceiling = high
        high *= 0.5
        f_high = observe(high)
    if f_high is None:
        raise ValueError("no valid ORE exercise boundary inside the alpha bound")
    if f_high == 0:
        return high
    if f_high < 0:
        low = high
        for _ in range(64):
            trial = min(max_alpha, 2.0 * low) if ceiling is None else low + (ceiling - low) * 0.5
            if trial <= low:
                break
            f_trial = observe(trial)
            if f_trial is None:
                ceiling = trial
            elif f_trial == 0:
                return trial
            elif f_trial > 0:
                high, f_high = trial, f_trial
                break
            else:
                low = trial
        if f_high < 0:
            raise ValueError("ORE calibration premium is unbracketed inside the supported alpha bound")

    for _ in range(bracket_steps):
        middle = 0.5 * (low + high)
        f_middle = observe(middle)
        if f_middle is None:
            raise ValueError("ORE exercise boundary unavailable inside the calibration bracket")
        if f_middle < 0.0:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)
