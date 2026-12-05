"""Dated local-currency cashflow arithmetic on supplied scenario paths."""
from __future__ import annotations

from math import isfinite

import numpy as np


def add_dated_cashflow_paths(marks: np.ndarray, paid: np.ndarray, *,
                             payment_row: int, amount_local: float,
                             discount_factors: np.ndarray,
                             fx_local_to_base: np.ndarray) -> None:
    """Accumulate discounted pre-payment marks and payment-date base cashflows."""
    marks = np.asarray(marks)
    paid = np.asarray(paid)
    discount_factors = np.asarray(discount_factors, dtype=float)
    fx_local_to_base = np.asarray(fx_local_to_base, dtype=float)
    if (marks.ndim != 2 or paid.shape != marks.shape
            or discount_factors.shape != (marks.shape[0],)
            or fx_local_to_base.shape != marks.shape
            or isinstance(payment_row, bool) or not isinstance(payment_row, int)
            or payment_row < 0 or payment_row >= marks.shape[0]
            or not isfinite(amount_local) or not np.isfinite(discount_factors).all()
            or np.any(discount_factors <= 0) or not np.isfinite(fx_local_to_base).all()
            or np.any(fx_local_to_base <= 0)):
        raise ValueError("dated cashflow paths have mismatched shapes or invalid values")
    discount_to_payment = discount_factors[payment_row]
    marks[:payment_row] += (amount_local * discount_to_payment
                            / discount_factors[:payment_row, None]
                            * fx_local_to_base[:payment_row])
    paid[payment_row] += amount_local * fx_local_to_base[payment_row]
