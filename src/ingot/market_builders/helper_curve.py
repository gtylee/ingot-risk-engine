"""Reusable helper-curve bootstrap and independent quote evidence."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math
from typing import Sequence

try:
    import QuantLib as ql
except ImportError as exc:
    raise RuntimeError("QuantLib-Python is required for helper curve construction") from exc

from ingot.market_builders.curve_nodes import DiscountCurveNodes


@dataclass(frozen=True, slots=True)
class HelperPillar:
    quote_key: str
    quote: float
    maturity: date
    implied_quote: float
    residual: float
    # Composite helpers report a market spread while solving a linked par
    # rate. Preserve both raw source components and the true target repricing.
    source_quote_components: tuple[tuple[str,float], ...] = ()
    target_quote_id: str | None = None
    target_quote: float | None = None
    target_implied_quote: float | None = None


def bootstrap_helper_curve(
    curve_id: str,
    entries: Sequence[tuple[str, float, ql.RateHelper, float]],
    *,
    asof: ql.Date,
    day_counter: ql.DayCounter,
    extrapolate: bool,
    residual_limit: float = 1e-8,
) -> tuple[ql.YieldTermStructure, tuple[HelperPillar, ...]]:
    """Bootstrap a discount curve from resolved helpers and verify quote repricing.

    Each tuple is ``(identity, quote, helper, source_unit_scale)``.  Instrument
    and source selection stay outside this function; it only performs the
    numerical bootstrap and freezes its resulting nodes.
    """
    rows = tuple(entries)
    if (not curve_id or not rows or asof.serialNumber() <= 0 or day_counter is None
            or type(extrapolate) is not bool
            or not math.isfinite(residual_limit) or residual_limit <= 0):
        raise ValueError("curve identity, helpers, and a positive residual limit are required")
    dates = [asof]
    pillars = []
    for identity, quote, helper, scale in rows:
        if (not identity or not math.isfinite(quote) or not math.isfinite(scale)
                or scale <= 0 or not isinstance(helper, ql.RateHelper)):
            raise ValueError("helper curve input is invalid")
        if helper.pillarDate() <= asof:
            raise ValueError("helper pillar must be after the explicit as-of date")
        dates.append(helper.pillarDate())
    curve = ql.PiecewiseLogLinearDiscount(
        asof,
        [helper for _, _, helper, _ in rows],
        day_counter,
    )
    if extrapolate:
        curve.enableExtrapolation()
    curve.discount(max(helper.latestDate() for _, _, helper, _ in rows))
    for identity, quote, helper, scale in rows:
        implied = float(helper.impliedQuote()) * scale
        residual = float(helper.quoteError()) * scale
        if (not math.isfinite(implied) or not math.isfinite(residual)
                or abs(residual) > residual_limit):
            raise ValueError(f"{curve_id} helper failed quote repricing at {identity}")
        pillars.append(HelperPillar(
            identity, quote, helper.pillarDate().to_date(),
            implied, residual))
    node_dates = tuple(curve.dates())
    frozen = DiscountCurveNodes.from_quantlib(
        node_dates, [curve.discount(day) for day in node_dates]
    ).to_quantlib(day_counter, extrapolate=extrapolate)
    return frozen, tuple(pillars)


__all__ = ["HelperPillar", "bootstrap_helper_curve"]
