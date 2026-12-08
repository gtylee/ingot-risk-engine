"""Signed coupon and discounted cashflow arithmetic."""
from __future__ import annotations

from math import isfinite


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def signed_coupon_amount(notional: float, accrual: float, rate: float,
                         payer: bool) -> float:
    """Return signed coupon cash using explicit payer direction."""
    notional = _finite(notional, "notional")
    accrual = _finite(accrual, "accrual")
    rate = _finite(rate, "rate")
    if notional <= 0 or accrual < 0 or not isinstance(payer, bool):
        raise ValueError("coupon notional, accrual, rate and payer direction are invalid")
    amount = notional * accrual * rate
    result = -amount if payer else amount
    if not isfinite(result):
        raise ValueError("coupon amount must be finite")
    return result


def discounted_cashflow_value(amount: float, discount_factor: float,
                              fx_local_to_base: float = 1.0) -> float:
    """Discount a signed local cashflow and convert it with an explicit FX factor."""
    amount = _finite(amount, "cashflow amount")
    discount_factor = _finite(discount_factor, "discount factor")
    fx_local_to_base = _finite(fx_local_to_base, "FX conversion")
    if discount_factor <= 0 or fx_local_to_base <= 0:
        raise ValueError("cashflow amount, discount factor and FX conversion are invalid")
    result = amount * discount_factor * fx_local_to_base
    if not isfinite(result):
        raise ValueError("discounted cashflow value must be finite")
    return result



def simple_forward_from_discounts(start, end, accrual):
    """Common simple-rate formula on validated scalar or array discounts."""
    return (start / end - 1.0) / accrual

__all__ = ["signed_coupon_amount", "discounted_cashflow_value"]
