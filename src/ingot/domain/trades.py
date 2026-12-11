"""Validated immutable INGOT domain values."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite
from pathlib import Path
from .validation import _currency, _date, _finite, _positive, _text


@dataclass(frozen=True, slots=True)
class SwapLeg:
    """Contractual leg terms; ``payer=True`` means the party pays this leg.

    Schedule dates are compiled by the market layer. ``day_count`` applies to
    paid coupon accrual; floating index conventions are resolved separately.
    Rates are decimal values and notionals are positive currency amounts; the
    payer flag carries direction rather than a negative notional.
    """
    payer: bool
    currency: str
    notional: float
    leg_type: str
    start: date
    end: date
    tenor: str
    calendar: str
    convention: str
    term_convention: str
    day_count: str
    fixed_rate: float | None = None
    index: str | None = None
    spread: float = 0.0
    fixing_days: int = 2
    fixing_days_explicit: bool = True
    payment_convention: str | None = None
    schedule_rule: str = "Forward"
    end_of_month: bool = False
    payment_lag: int = 0
    payment_calendar: str | None = None
    first_date: date | None = None
    next_to_last_date: date | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.payer, bool):
            raise ValueError("payer must be bool")
        ccy = _text(self.currency, "currency", upper=True)
        if len(ccy) != 3 or not ccy.isalpha():
            raise ValueError("currency must be a three-letter currency code")
        object.__setattr__(self, "currency", ccy)
        _finite(self.notional, "notional")
        if self.notional <= 0:
            raise ValueError("notional must be positive")
        kind = _text(self.leg_type, "leg_type").lower()
        if kind not in {"fixed", "float"}:
            raise ValueError(f"unsupported leg_type: {self.leg_type!r}")
        object.__setattr__(self, "leg_type", kind)
        _date(self.start, "start")
        _date(self.end, "end")
        if self.end <= self.start:
            raise ValueError("end must be after start")
        for name in ("tenor", "calendar", "convention", "term_convention", "day_count"):
            object.__setattr__(self, name, _text(getattr(self, name), name))
        payment_convention = self.convention if self.payment_convention is None else self.payment_convention
        object.__setattr__(self, "payment_convention",
                           _text(payment_convention, "payment_convention"))
        object.__setattr__(self, "schedule_rule", _text(
            self.schedule_rule, "schedule_rule").title())
        if self.schedule_rule not in {"Forward", "Backward"}:
            raise ValueError("schedule_rule must be Forward or Backward")
        if not isinstance(self.end_of_month, bool):
            raise ValueError("end_of_month must be bool")
        if (isinstance(self.payment_lag, bool) or not isinstance(self.payment_lag, int)
                or self.payment_lag < 0):
            raise ValueError("payment_lag must be a non-negative integer")
        payment_calendar = self.calendar if self.payment_calendar is None else self.payment_calendar
        object.__setattr__(self, "payment_calendar",
                           _text(payment_calendar, "payment_calendar"))
        for name in ("first_date", "next_to_last_date"):
            value = getattr(self, name)
            if value is not None:
                _date(value, name)
                if not self.start < value < self.end:
                    raise ValueError(f"{name} must be strictly inside the swap schedule")
        if (self.first_date is not None and self.next_to_last_date is not None
                and self.first_date >= self.next_to_last_date):
            raise ValueError("first_date must precede next_to_last_date")
        if self.fixed_rate is not None:
            _finite(self.fixed_rate, "fixed_rate")
        if kind == "fixed" and self.fixed_rate is None:
            raise ValueError("fixed leg requires fixed_rate")
        if kind == "float" and (self.index is None or not self.index.strip()):
            raise ValueError("floating leg requires an index")
        if self.index is not None:
            object.__setattr__(self, "index", _text(self.index, "index"))
        _finite(self.spread, "spread")
        if isinstance(self.fixing_days, bool) or not isinstance(self.fixing_days, int) or self.fixing_days < 0:
            raise ValueError("fixing_days must be a non-negative integer")
        if not isinstance(self.fixing_days_explicit, bool):
            raise ValueError("fixing_days_explicit must be bool")


@dataclass(frozen=True, slots=True)
class Swap:
    """One trade with ordered contractual legs and reporting identifiers."""
    trade_id: str
    counterparty: str
    netting_set: str
    legs: tuple[SwapLeg, ...]

    def __post_init__(self) -> None:
        for name in ("trade_id", "counterparty", "netting_set"):
            object.__setattr__(self, name, _text(getattr(self, name), name))
        legs = tuple(self.legs)
        if not legs or any(not isinstance(leg, SwapLeg) for leg in legs):
            raise ValueError("legs must contain at least one SwapLeg")
        object.__setattr__(self, "legs", legs)


@dataclass(frozen=True, slots=True)
class FXForward:
    """FX exchange with explicit value, settlement and fixing dates.

    ``maturity`` is the contractual value date. For a cash settlement the
    settlement currency and fixing date identify the single-currency payout;
    ``payment_date`` may follow the value date. Physical trades leave those
    optional terms empty.
    """
    trade_id: str
    counterparty: str
    netting_set: str
    maturity: date
    bought_currency: str
    bought_amount: float
    sold_currency: str
    sold_amount: float
    settlement: str = "Physical"
    settlement_currency: str | None = None
    fixing_index: str | None = None
    fixing_date: date | None = None
    payment_date: date | None = None

    def __post_init__(self) -> None:
        for name in ("trade_id", "counterparty", "netting_set"):
            object.__setattr__(self, name, _text(getattr(self, name), name))
        _date(self.maturity, "maturity")
        for name in ("bought_currency", "sold_currency"):
            object.__setattr__(self, name, _currency(getattr(self, name), name))
        if self.bought_currency == self.sold_currency:
            raise ValueError("FX forward currencies must differ")
        for name in ("bought_amount", "sold_amount"):
            _positive(getattr(self, name), name)
        settlement = _text(self.settlement, "settlement").title()
        if settlement not in {"Physical", "Cash"}:
            raise ValueError("settlement must be Physical or Cash")
        object.__setattr__(self, "settlement", settlement)
        for name in ("fixing_date", "payment_date"):
            value = getattr(self, name)
            if value is not None:
                _date(value, name)
        if settlement == "Physical":
            if any(value is not None for value in
                   (self.settlement_currency, self.fixing_index, self.fixing_date)):
                raise ValueError("physical FX forwards cannot carry cash settlement terms")
        else:
            if (self.settlement_currency is None or self.fixing_index is None or self.fixing_date is None
                    or self.payment_date is None):
                raise ValueError("cash FX forwards require settlement currency, fixing index/date and payment date")
            object.__setattr__(self, "settlement_currency",
                               _currency(self.settlement_currency, "settlement_currency"))
            object.__setattr__(self, "fixing_index", _text(self.fixing_index, "fixing_index").upper())
            if self.settlement_currency not in {self.bought_currency, self.sold_currency}:
                raise ValueError("cash FX settlement currency must be one of the contract currencies")
            if not self.fixing_date <= self.maturity <= self.payment_date:
                raise ValueError("cash FX dates must satisfy fixing <= value <= payment")


@dataclass(frozen=True, slots=True)
class FXSwap:
    """Native ORE FX swap terms; components retain near/far attribution."""
    trade_id: str
    counterparty: str
    netting_set: str
    near_date: date
    near_bought_currency: str
    near_bought_amount: float
    near_sold_currency: str
    near_sold_amount: float
    far_date: date
    far_bought_amount: float
    far_sold_amount: float
    settlement: str = "Physical"

    def __post_init__(self) -> None:
        for name in ("trade_id", "counterparty", "netting_set"):
            object.__setattr__(self, name, _text(getattr(self, name), name))
        _date(self.near_date, "near_date")
        _date(self.far_date, "far_date")
        if self.far_date <= self.near_date:
            raise ValueError("far_date must follow near_date")
        for name in ("near_bought_currency", "near_sold_currency"):
            object.__setattr__(self, name, _currency(getattr(self, name), name))
        if self.near_bought_currency == self.near_sold_currency:
            raise ValueError("FX swap currencies must differ")
        for name in ("near_bought_amount", "near_sold_amount", "far_bought_amount", "far_sold_amount"):
            _positive(getattr(self, name), name)
        settlement = _text(self.settlement, "settlement").title()
        if settlement not in {"Physical", "Cash"}:
            raise ValueError("FX swap settlement must be Physical or Cash")
        object.__setattr__(self, "settlement", settlement)

    def components(self) -> tuple[FXForward, FXForward]:
        """Return ORE's signed `-near + far` as independent deliverable legs."""
        near = FXForward(
            f"{self.trade_id}.near", self.counterparty, self.netting_set,
            self.near_date, self.near_bought_currency, self.near_bought_amount,
            self.near_sold_currency, self.near_sold_amount,
            payment_date=self.near_date,
        )
        far = FXForward(
            f"{self.trade_id}.far", self.counterparty, self.netting_set,
            self.far_date, self.near_sold_currency, self.far_bought_amount,
            self.near_bought_currency, self.far_sold_amount,
            payment_date=self.far_date,
        )
        return near, far


@dataclass(frozen=True, slots=True)
class CapFloorTrade:
    """Raw contractual terms for one vanilla single-strike cap or floor.

    The schedule is compiled separately by the market layer. ``index_day_count``
    governs the projected index coupon while ``coupon_day_count`` governs the
    paid coupon amount.
    """
    trade_id: str
    counterparty: str
    netting_set: str
    currency: str
    index: str
    option_type: str
    position: float
    notional: float
    strike: float
    spread: float
    gearing: float
    start: date
    end: date
    index_period: str
    calendar: str
    convention: str
    term_convention: str
    coupon_day_count: str
    index_day_count: str
    fixing_days: int = 2
    fixing_days_explicit: bool = True
    in_arrears: bool = False

    def __post_init__(self) -> None:
        for name in ("trade_id", "counterparty", "netting_set", "index", "index_period",
                     "calendar", "convention", "term_convention", "coupon_day_count", "index_day_count"):
            object.__setattr__(self, name, _text(getattr(self, name), name))
        object.__setattr__(self, "currency", _currency(self.currency, "currency"))
        kind = _text(self.option_type, "option_type").lower()
        if kind not in {"cap", "floor"}:
            raise ValueError("option_type must be cap or floor")
        object.__setattr__(self, "option_type", kind)
        for name in ("position", "notional", "strike", "spread", "gearing"):
            _finite(getattr(self, name), name)
        if self.position not in {-1.0, 1.0}:
            raise ValueError("position must be -1 or 1")
        if self.notional <= 0:
            raise ValueError("notional must be positive")
        if self.gearing == 0:
            raise ValueError("gearing must be non-zero")
        _date(self.start, "start")
        _date(self.end, "end")
        if self.end <= self.start:
            raise ValueError("end must be after start")
        if isinstance(self.fixing_days, bool) or not isinstance(self.fixing_days, int) or self.fixing_days < 0:
            raise ValueError("fixing_days must be a non-negative integer")
        if type(self.in_arrears) is not bool:
            raise ValueError("cap/floor in_arrears must be explicit bool")
        if not isinstance(self.fixing_days_explicit, bool):
            raise ValueError("fixing_days_explicit must be bool")

Trade = Swap | FXForward | FXSwap | CapFloorTrade
