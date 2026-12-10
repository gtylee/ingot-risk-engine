"""Resolved cash-settled European FX option terms."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite


@dataclass(frozen=True, slots=True)
class FxOptionContract:
    """FX option contract in explicit bought/sold currency orientation.

    ``bought_amount`` and ``sold_amount`` define the strike. Exercise dates,
    settlement and premium terms remain contractual data; a pricing adapter
    may support a strict subset and must reject the rest before valuation.
    """

    trade_id: str
    expiry: date
    option_type: str
    bought_currency: str
    bought_amount: float
    sold_currency: str
    sold_amount: float
    position: int = 1
    counterparty: str = ""
    netting_set: str = ""
    style: str = "European"
    settlement: str = "Cash"
    settlement_method: str | None = None
    settlement_date: date | None = None
    exercise_dates: tuple[date, ...] = ()
    premium_amount: float = 0.0
    premium_currency: str | None = None
    premium_pay_date: date | None = None

    def __post_init__(self) -> None:
        if (not isinstance(self.trade_id, str) or not self.trade_id.strip()
                or isinstance(self.expiry, datetime) or not isinstance(self.expiry, date)):
            raise ValueError("FX option needs a trade ID and calendar expiry")
        option = self.option_type.strip().title() if isinstance(self.option_type, str) else ""
        bought, sold = self.bought_currency.strip().upper(), self.sold_currency.strip().upper()
        if (option not in {"Call", "Put"} or len(bought) != 3 or len(sold) != 3
                or not bought.isalpha() or not sold.isalpha() or bought == sold):
            raise ValueError("FX option type and distinct currency codes are required")
        for name in ("bought_amount", "sold_amount"):
            amount = getattr(self, name)
            if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not isfinite(amount) or amount <= 0:
                raise ValueError("FX option currency amounts must be positive and finite")
        if isinstance(self.position, bool) or self.position not in {-1, 1}:
            raise ValueError("FX option position must be long or short")
        for name in ("counterparty", "netting_set"):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise ValueError(f"{name} must be text")
            object.__setattr__(self, name, value.strip())
        style = self.style.strip().title() if isinstance(self.style, str) else ""
        settlement = self.settlement.strip().title() if isinstance(self.settlement, str) else ""
        if style not in {"European", "Bermudan", "American"}:
            raise ValueError("FX option style must be European, Bermudan or American")
        if settlement not in {"Cash", "Physical"}:
            raise ValueError("FX option settlement must be Cash or Physical")
        if self.settlement_method is not None and (
                not isinstance(self.settlement_method, str) or not self.settlement_method.strip()):
            raise ValueError("settlement_method must be non-empty text when supplied")
        if self.settlement_date is not None and (
                isinstance(self.settlement_date, datetime)
                or not isinstance(self.settlement_date, date)
                or self.settlement_date < self.expiry):
            raise ValueError("settlement_date must be a calendar date on or after expiry")
        dates = tuple(self.exercise_dates) if self.exercise_dates else (self.expiry,)
        if (not dates or any(isinstance(day, datetime) or not isinstance(day, date) for day in dates)
                or any(left >= right for left, right in zip(dates, dates[1:]))
                or dates[-1] != self.expiry):
            raise ValueError("exercise_dates must be strictly increasing and end at expiry")
        if style == "European" and len(dates) != 1:
            raise ValueError("European FX options require exactly one exercise date")
        if (isinstance(self.premium_amount, bool)
                or not isinstance(self.premium_amount, (int, float))
                or not isfinite(self.premium_amount) or self.premium_amount < 0):
            raise ValueError("premium_amount must be finite and nonnegative")
        premium_currency = self.premium_currency
        if premium_currency is not None:
            premium_currency = premium_currency.strip().upper()
            if len(premium_currency) != 3 or not premium_currency.isalpha():
                raise ValueError("premium_currency must be a three-letter currency code")
        if self.premium_amount and (premium_currency is None or self.premium_pay_date is None):
            raise ValueError("a nonzero premium requires currency and pay date")
        if self.premium_pay_date is not None and (
                isinstance(self.premium_pay_date, datetime)
                or not isinstance(self.premium_pay_date, date)):
            raise ValueError("premium_pay_date must be a calendar date")
        object.__setattr__(self, "option_type", option)
        object.__setattr__(self, "bought_currency", bought)
        object.__setattr__(self, "sold_currency", sold)
        object.__setattr__(self, "style", style)
        object.__setattr__(self, "settlement", settlement)
        object.__setattr__(self, "exercise_dates", dates)
        object.__setattr__(self, "premium_currency", premium_currency)
        if self.settlement_method is not None:
            object.__setattr__(self, "settlement_method", self.settlement_method.strip())

    @property
    def strike(self) -> float:
        """Strike in sold currency per one unit of bought currency."""
        return float(self.sold_amount) / float(self.bought_amount)

    @property
    def maturity(self) -> date:
        """Last live contractual date, including an unpaid premium cashflow."""
        if self.premium_amount and self.premium_pay_date is not None:
            return max(self.expiry, self.premium_pay_date)
        return self.expiry

    def require_cash_at_expiry(self) -> None:
        """Enforce the lifecycle represented by the supported FX option engines."""
        if (self.style != "European" or self.settlement != "Cash"
                or self.settlement_method is not None
                or (self.settlement_date is not None and self.settlement_date != self.expiry)):
            raise ValueError(
                "FX option pricing supports European cash settlement at expiry only")
        if (self.premium_amount and self.premium_currency not in {
                self.bought_currency, self.sold_currency}):
            raise ValueError("FX option premium currency must match a contracted currency")

    @property
    def call_put(self) -> str:
        """ORE-facing spelling for the option right."""
        return self.option_type
