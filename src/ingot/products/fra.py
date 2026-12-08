"""Resolved FRA valuation formulas shared by source adapters."""
from __future__ import annotations

from math import isfinite


def fra_settlement_amount(notional: float, strike: float, forward: float,
                          accrual_fraction: float, *, long: bool,
                          settled_in_advance: bool) -> float:
    """Signed FRA amount under the explicitly selected settlement timing."""
    if (not isinstance(long, bool) or not isinstance(settled_in_advance, bool)
            or not isfinite(notional) or notional <= 0 or not isfinite(strike)
            or not isfinite(forward) or not isfinite(accrual_fraction)
            or accrual_fraction <= 0):
        raise ValueError("FRA inputs must be finite with positive notional and accrual")
    denominator = 1.0 + forward * accrual_fraction if settled_in_advance else 1.0
    if denominator <= 0 or not isfinite(denominator):
        raise ValueError("FRA settlement denominator must be positive and finite")
    return fra_payoff(notional, strike, forward, accrual_fraction, denominator, long=long)


def fra_payoff(notional, strike, forward, accrual_fraction, denominator, *, long: bool):
    """Common arithmetic for scalar and graph-bearing inputs. Caller validates.

    Denominator is one for end payment, or 1+forward*accrual for advance.
    """
    sign = 1.0 if long else -1.0
    return sign * notional * (forward - strike) * accrual_fraction / denominator
