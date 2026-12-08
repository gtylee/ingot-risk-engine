"""Immutable equity option terms, independent of market data and pricing engines."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from ingot.domain.validation import _currency, _date, _positive, _text
from ingot.errors import UnsupportedInputError


@dataclass(frozen=True, slots=True)
class EquityOptionContract:
    """One European option on an equity quoted in its own currency.

    Quantity is the positive number of underlying units, strike is currency per
    unit, and position is +1 (long) or -1 (short). This first valuation lane
    supports cash settlement on the exercise date. Premium, delayed or physical
    settlement, and exercise/lifecycle observations are not represented.
    """

    trade_id: str
    counterparty: str
    netting_set: str
    underlying_id: str
    currency: str
    expiry: date
    option_type: str
    strike: float
    quantity: float
    position: int = 1
    exercise_style: str = "European"
    settlement: str = "Cash"
    settlement_date: date | None = None

    def __post_init__(self) -> None:
        for field in ("trade_id", "counterparty", "netting_set", "underlying_id"):
            object.__setattr__(self, field, _text(getattr(self, field), field))
        object.__setattr__(self, "currency", _currency(self.currency, "option currency"))
        _date(self.expiry, "option expiry")
        option_type = _text(self.option_type, "option_type").title()
        if option_type not in {"Call", "Put"}:
            raise ValueError("option_type must be Call or Put")
        object.__setattr__(self, "option_type", option_type)
        for field in ("strike", "quantity"):
            value = getattr(self, field)
            _positive(value, field)
            object.__setattr__(self, field, float(value))
        if type(self.position) is not int or self.position not in {-1, 1}:
            raise ValueError("equity option position must be +1 (long) or -1 (short)")
        style = _text(self.exercise_style, "exercise_style").title()
        settlement = _text(self.settlement, "settlement").title()
        if style != "European":
            raise UnsupportedInputError("equity option pricing requires European exercise")
        if settlement != "Cash":
            raise UnsupportedInputError("equity option pricing requires cash settlement")
        settlement_date = self.expiry if self.settlement_date is None else self.settlement_date
        _date(settlement_date, "settlement_date")
        if settlement_date != self.expiry:
            raise UnsupportedInputError("equity option pricing requires settlement on expiry")
        object.__setattr__(self, "exercise_style", style)
        object.__setattr__(self, "settlement", settlement)
        object.__setattr__(self, "settlement_date", settlement_date)
