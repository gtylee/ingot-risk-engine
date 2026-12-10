"""Common-path CVA hazard buckets and their CDS-spread conversion.

The exposure paths are held fixed across every credit bump.  This is the
common-random-number contract used by ORE's CVA spread sensitivity: only the
counterparty survival curve changes, while the source exposure profile and
discount curve stay frozen.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import floor, isfinite
from typing import Callable, Sequence

import numpy as np


@dataclass(frozen=True, slots=True)
class CvaCreditBucket:
    tenor: str
    time: float
    cva_hazard_delta: float
    cva_per_spread: float


@dataclass(frozen=True, slots=True)
class CvaSpreadSensitivity:
    base_cva: float
    buckets: tuple[CvaCreditBucket, ...]
    hazard_jacobian: tuple[tuple[float, ...], ...]
    maximum_linear_residual: float
    path_ids: tuple[int | str, ...]


def calculate_cva_spread_sensitivity(
    *,
    dates: Sequence[float],
    exposure_paths: Sequence[Sequence[float]],
    path_ids: Sequence[int | str],
    survival_probability: Callable[[float], float],
    discount_factor: Callable[[float], float],
    recovery: float,
    tenors: Sequence[tuple[str, float]],
    hazard_shift: float = 1e-4,
) -> CvaSpreadSensitivity:
    """Calculate ORE-style CVA hazard buckets and CDS-spread sensitivities.

    ``exposure_paths`` is already-numeraire-deflated positive exposure in
    ``[date, path]`` order. Row zero is the as-of observation and is excluded
    from default integration; future rows are averaged over the same ordered
    ``path_ids`` for base and bumped calculations. Tenor shifts are cumulative
    piecewise hazard bumps with a flat final bucket, matching the pinned ORE
    calculator.

    CDS spread conversion uses the pinned ORE helper convention: half-year
    premium periods, period-end default payment, and the caller's explicit
    discount curve. Unsupported non-half-year tenors fail closed.
    """
    t = np.asarray(tuple(dates), dtype=np.float64)
    epe = np.asarray(exposure_paths, dtype=np.float64)
    ids = tuple(path_ids)
    buckets = tuple((str(name), float(time)) for name, time in tenors)
    if (t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or t[0] != 0.0
            or np.any(np.diff(t) <= 0.0)):
        raise ValueError("CVA dates must be finite, increasing times beginning at zero")
    if (epe.shape != (len(t), len(ids)) or not len(ids) or not np.isfinite(epe).all()
            or np.any(epe < 0.0)):
        raise ValueError("positive exposure paths must have [date, path] dimensions")
    if len(set(ids)) != len(ids):
        raise ValueError("CVA path identities must be unique and ordered")
    if (not isfinite(recovery) or not 0 <= recovery < 1
            or not isfinite(hazard_shift) or hazard_shift <= 0):
        raise ValueError("recovery and hazard shift are outside their valid ranges")
    if (not buckets or any(not name or not isfinite(time) or time <= 0 for name, time in buckets)
            or any(a[1] >= b[1] for a, b in zip(buckets, buckets[1:]))):
        raise ValueError("CVA credit bucket tenors must be named and strictly increasing")

    shift_times = np.asarray([time for _, time in buckets], dtype=np.float64)
    if np.any(shift_times > t[-1] + 1e-10):
        raise ValueError("CVA sensitivity tenor exceeds exposure horizon")

    def survival(time: float, shifted_bucket: int | None = None) -> float:
        base = float(survival_probability(time))
        if not isfinite(base) or not 0 < base <= 1:
            raise ValueError("survival curve returned a value outside (0, 1]")
        if shifted_bucket is None:
            return base
        lower = 0.0 if shifted_bucket == 0 else float(shift_times[shifted_bucket - 1])
        upper = float(shift_times[shifted_bucket])
        last = shifted_bucket == len(shift_times) - 1
        if time < lower:
            return base
        width = time - lower if time >= upper and last else min(time, upper) - lower
        return base * float(np.exp(-hazard_shift * max(0.0, width)))

    def cva(shifted_bucket: int | None = None) -> float:
        total = 0.0
        for index in range(1, len(t)):
            s0 = survival(float(t[index - 1]), shifted_bucket)
            s1 = survival(float(t[index]), shifted_bucket)
            # Keep pathwise exposure values intact until reduction, so each
            # bump uses identical draws and identical path ordering.
            ee = float(np.mean(epe[index], dtype=np.float64))
            total += (1.0 - recovery) * (s0 - s1) * ee
        return total

    base_cva = cva()
    hazard_deltas = np.asarray([cva(i) - base_cva for i in range(len(buckets))])

    def fair_spread(term: int, shifted_bucket: int | None = None) -> float:
        maturity = float(shift_times[term])
        steps = int(floor(maturity / 0.5 + 0.5))
        if steps < 1 or abs(maturity - 0.5 * steps) >= 0.05:
            raise ValueError("CVA spread tenor must align to a half-year ORE helper period")
        risky_leg = 0.0
        premium_leg = 0.0
        for period in range(1, steps + 1):
            left, right = 0.5 * (period - 1), 0.5 * period
            s0, s1 = survival(left, shifted_bucket), survival(right, shifted_bucket)
            discount = float(discount_factor(right))
            if not isfinite(discount) or discount <= 0:
                raise ValueError("discount curve returned a non-positive or non-finite value")
            risky_leg += (s0 - s1) * discount
            premium_leg += 0.5 * s1 * discount
        if premium_leg <= 0:
            raise ValueError("CDS premium annuity is non-positive")
        return (1.0 - recovery) * risky_leg / premium_leg

    # Rows are hazard buckets and columns are quoted CDS tenors. The matrix is
    # lower triangular for the cumulative bucket shift convention.
    jacobian = np.zeros((len(buckets), len(buckets)), dtype=np.float64)
    for tenor_index in range(len(buckets)):
        base_spread = fair_spread(tenor_index)
        for bucket_index in range(tenor_index + 1):
            bumped = fair_spread(tenor_index, bucket_index)
            jacobian[bucket_index, tenor_index] = (bumped - base_spread) / hazard_shift
    condition = float(np.linalg.cond(jacobian))
    if not isfinite(condition) or condition > 1e12:
        raise ValueError("CVA CDS-spread Jacobian is singular or ill-conditioned")
    spread_risk = np.linalg.solve(jacobian, hazard_deltas)
    residual = float(np.max(np.abs(jacobian @ spread_risk - hazard_deltas)))
    if not np.isfinite(spread_risk).all() or residual > 1e-9:
        raise ValueError("CVA spread conversion failed its linear reconciliation")
    result = tuple(CvaCreditBucket(name, time, float(hazard_deltas[i]), float(spread_risk[i]))
                   for i, (name, time) in enumerate(buckets))
    return CvaSpreadSensitivity(base_cva, result,
                                tuple(tuple(float(x) for x in row) for row in jacobian),
                                residual, ids)


__all__ = ["CvaCreditBucket", "CvaSpreadSensitivity", "calculate_cva_spread_sensitivity"]
