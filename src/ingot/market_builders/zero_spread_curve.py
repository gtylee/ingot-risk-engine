"""Configured zero-spread term structures with maturity-bound quotes."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math
from typing import Sequence

import QuantLib as ql


@dataclass(frozen=True, slots=True)
class ZeroSpreadPoint:
    """One spread quote already resolved to its source maturity date."""

    maturity: date
    spread: float


def build_zero_spread_curve(
    reference_curve: ql.YieldTermStructure,
    points: Sequence[ZeroSpreadPoint],
    *,
    compounding: int = ql.Continuous,
    frequency: int = ql.NoFrequency,
) -> ql.YieldTermStructure:
    """Apply piecewise zero spreads to a reference curve.

    ORE constructs a `PiecewiseZeroSpreadedTermStructure` from parallel date
    and quote-handle vectors. Keep each source quote attached to its resolved
    maturity while sorting, as fixed in ORE commit c63a16f.
    """
    rows = tuple(points)
    if not isinstance(reference_curve, ql.YieldTermStructure):
        raise ValueError("a QuantLib reference curve is required")
    if not rows or any(
        not isinstance(row, ZeroSpreadPoint)
        or not isinstance(row.maturity, date)
        or not math.isfinite(row.spread)
        for row in rows
    ):
        raise ValueError("finite zero-spread points with maturity dates are required")

    asof = reference_curve.referenceDate()
    resolved = tuple(
        sorted(
            rows,
            key=lambda row: (row.maturity, row.spread),
        )
    )
    maturities = tuple(row.maturity for row in resolved)
    if len(set(maturities)) != len(maturities):
        raise ValueError("zero-spread maturities must be unique")
    dates = [ql.Date.from_date(day) for day in maturities]
    if dates[0] <= asof:
        raise ValueError("zero-spread maturities must follow the reference date")

    # The parallel vectors are built from the same sorted rows so quote/maturity
    # identity is preserved even when the XML or market loader order is shuffled.
    spreads = [ql.QuoteHandle(ql.SimpleQuote(row.spread)) for row in resolved]
    return ql.PiecewiseZeroSpreadedTermStructure(
        ql.YieldTermStructureHandle(reference_curve),
        spreads,
        dates,
        compounding,
        frequency,
    )


__all__ = ["ZeroSpreadPoint", "build_zero_spread_curve"]
