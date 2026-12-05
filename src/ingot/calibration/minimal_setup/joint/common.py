"""Small shared date and probability helpers for source joint calibration."""
from __future__ import annotations

from datetime import date
from math import erf, isfinite, sqrt

from ingot.curve_views import ContinuousCurveView

def _time(day: date, asof: date, clock: str) -> float:
    denominator = 360.0 if clock == "ACT/360" else 365.0
    if clock not in {"ACT/360", "ACT/365F"}:
        raise ValueError(f"unsupported source LGM calibration clock {clock}")
    return (day - asof).days / denominator


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def _date_df(curve: ContinuousCurveView, day: date) -> float:
    value = float(curve.discount_date(day))
    if not isfinite(value) or value <= 0:
        raise ValueError("source curve produced a non-positive dated discount")
    return value
