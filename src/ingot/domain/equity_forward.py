"""Immutable terms of a linear equity forward."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from ingot.domain.validation import _currency, _date, _positive, _text


@dataclass(frozen=True, slots=True)
class EquityForwardContract:
    """Single-currency forward, paying its signed cash difference at maturity."""

    trade_id: str
    counterparty: str
    netting_set: str
    underlying_id: str
    currency: str
    maturity: date
    strike: float
    quantity: float
    position: int

    def __post_init__(self) -> None:
        for field in ("trade_id", "counterparty", "netting_set", "underlying_id"):
            object.__setattr__(self, field, _text(getattr(self, field), field))
        object.__setattr__(self, "currency", _currency(self.currency, "equity forward currency"))
        _date(self.maturity, "equity forward maturity")
        for field in ("strike", "quantity"):
            _positive(getattr(self, field), field)
            object.__setattr__(self, field, float(getattr(self, field)))
        if type(self.position) is not int or self.position not in {-1, 1}:
            raise ValueError("equity forward position must be +1 or -1")
