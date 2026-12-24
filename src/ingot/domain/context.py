"""Validated immutable INGOT domain values."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite
from pathlib import Path
from .validation import _date, _text


@dataclass(frozen=True, slots=True)
class ValuationContext:
    """As-of date and reporting base currency shared by a valuation run."""
    asof: date
    base_currency: str
    include_asof_swap_payments: bool = False

    def __post_init__(self) -> None:
        _date(self.asof, "asof")
        if not isinstance(self.include_asof_swap_payments, bool):
            raise ValueError("include_asof_swap_payments must be a bool")
        ccy = _text(self.base_currency, "base_currency", upper=True)
        if len(ccy) != 3 or not ccy.isalpha():
            raise ValueError("base_currency must be a three-letter currency code")
        object.__setattr__(self, "base_currency", ccy)

    def includes_swap_payment(self, payment_date: date) -> bool:
        """Select live payments; earlier dates are never part of trade NPV."""
        return payment_date > self.asof or (
            self.include_asof_swap_payments and payment_date == self.asof)
