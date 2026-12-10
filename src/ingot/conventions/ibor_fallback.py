"""Pinned ORE default Ibor fallback conventions and discount mapping."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import exp, log

import QuantLib as ql


@dataclass(frozen=True, slots=True)
class IborFallbackRecipe:
    """ORE ``IborFallbackConfig`` rule with ORE's spread-on-reference semantics."""

    original_index: str
    replacement_index: str
    spread: float
    switch_date: date


# Defaults from ORE 1.16's IborFallbackConfig. Explicit curve-config values
# take precedence over these defaults at the caller's resolution boundary.
ORE_DEFAULT_IBOR_FALLBACKS = {
    "EUR-EONIA": IborFallbackRecipe(
        "EUR-EONIA", "EUR-ESTER", 0.00085, date(2022, 1, 1)),
}


def ibor_fallback_discount(
    recipe: IborFallbackRecipe, asof: date, maturity: date,
    original_curve: ql.YieldTermStructure,
    replacement_curve: ql.YieldTermStructure,
) -> float:
    """Apply ORE's ``IborFallbackCurve`` formula to a selected index curve.

    Before the configured switch, ORE exposes the original forwarding curve.
    At/after the switch it maps the replacement RFR curve by applying the
    spread to the original index's one-period reference coupon, exactly as
    ``SpreadedIndexYieldCurve(..., spreadOnReference=true)`` does.
    """
    if maturity < asof:
        raise ValueError("fallback maturity precedes curve reference date")
    if original_curve.referenceDate() != ql.Date.from_date(asof) or (
        replacement_curve.referenceDate() != ql.Date.from_date(asof)
    ):
        raise ValueError("fallback dependencies differ from valuation date")
    t = replacement_curve.dayCounter().yearFraction(
        replacement_curve.referenceDate(), ql.Date.from_date(maturity))
    if asof < recipe.switch_date:
        return float(original_curve.discount(ql.Date.from_date(maturity)))
    if maturity == asof:
        return 1.0
    # EONIA is an overnight index: ORE uses originalIndex.tenor() (one day)
    # and its Actual/360 coupon clock to annualise the fixed fallback spread.
    eonia = ql.Eonia()
    end = ql.Date.from_date(asof) + eonia.tenor()
    coupon_time = eonia.dayCounter().yearFraction(ql.Date.from_date(asof), end)
    curve_time = replacement_curve.dayCounter().yearFraction(
        replacement_curve.referenceDate(), end)
    if coupon_time <= 0 or curve_time <= 0:
        raise ValueError("fallback spread reference period is not positive")
    annualized_spread = log(1.0 + coupon_time * recipe.spread) / curve_time
    return float(replacement_curve.discount(ql.Date.from_date(maturity))
                 * exp(-t * annualized_spread))


__all__ = ["IborFallbackRecipe", "ORE_DEFAULT_IBOR_FALLBACKS", "ibor_fallback_discount"]
