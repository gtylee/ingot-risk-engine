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


def bootstrap_helper_curve(
    curve_id: str,
    entries: Sequence[tuple[str, float, ql.RateHelper, float]],
    *,
    residual_limit: float = 1e-8,
) -> tuple[ql.YieldTermStructure, tuple[HelperPillar, ...]]:
    """Bootstrap a discount curve from resolved helpers and verify quote repricing.

    Each tuple is ``(identity, quote, helper, source_unit_scale)``.  Instrument
    and source selection stay outside this function; it only performs the
    numerical bootstrap and freezes its resulting nodes.
    """
    rows = tuple(entries)
    if not curve_id or not rows or not math.isfinite(residual_limit) or residual_limit <= 0:
        raise ValueError("curve identity, helpers, and a positive residual limit are required")
    dates = [ql.Settings.instance().evaluationDate]
    pillars = []
    for identity, quote, helper, scale in rows:
        if (not identity or not math.isfinite(quote) or not math.isfinite(scale)
                or scale <= 0 or not isinstance(helper, ql.RateHelper)):
            raise ValueError("helper curve input is invalid")
        dates.append(helper.latestDate())
    curve = ql.PiecewiseLogLinearDiscount(
        ql.Settings.instance().evaluationDate,
        [helper for _, _, helper, _ in rows],
        ql.Actual365Fixed(),
    )
    curve.enableExtrapolation()
    curve.discount(max(helper.latestDate() for _, _, helper, _ in rows))
    for identity, quote, helper, scale in rows:
        implied = float(helper.impliedQuote()) * scale
        residual = float(helper.quoteError()) * scale
        if (not math.isfinite(implied) or not math.isfinite(residual)
                or abs(residual) > residual_limit):
            raise ValueError(f"{curve_id} helper failed quote repricing at {identity}")
        pillars.append(HelperPillar(
            identity, quote, date(helper.latestDate().year(), helper.latestDate().month(),
                                  helper.latestDate().dayOfMonth()),
            implied, residual))
    node_dates = sorted(set(dates))
    frozen = DiscountCurveNodes.from_quantlib(
        node_dates, [curve.discount(day, True) for day in node_dates]
    ).to_quantlib(ql.Actual365Fixed())
    return frozen, tuple(pillars)


__all__ = ["HelperPillar", "bootstrap_helper_curve"]
