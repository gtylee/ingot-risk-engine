"""Validated immutable INGOT domain values."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite
from pathlib import Path
from .validation import _currency, _date, _finite, _positive, _text


@dataclass(frozen=True, slots=True)
class CashflowSpec:
    """Contract-only scheduled payment before coupon or discount evaluation.

    Exactly one of ``fixed_rate`` and ``index`` identifies coupon construction.
    ``accrual`` is the payment amount's year fraction, not necessarily the
    forwarding index accrual.
    """
    trade_id: str
    leg_no: int
    cashflow_no: int
    pay_date: date
    accrual_start: date
    accrual_end: date
    accrual: float
    notional: float
    payer: bool
    currency: str
    fixed_rate: float | None = None
    index: str | None = None
    spread: float = 0.0
    fixing_date: date | None = None
    index_maturity_date: date | None = None
    index_value_date: date | None = None
    index_accrual: float | None = None
    index_day_count: str | None = None
    coupon_day_count: str | None = None
    gearing: float = 1.0

    def __post_init__(self) -> None:
        # Validate structural fields using the identical evaluated cashflow contract.
        CompiledCashflow(
            self.trade_id, self.leg_no, self.cashflow_no, self.pay_date,
            self.accrual_start, self.accrual_end, self.accrual,
            self.notional, 0.0, self.payer, self.currency, 1.0, self.fixing_date,
        )
        object.__setattr__(self, "trade_id", _text(self.trade_id, "trade_id"))
        object.__setattr__(self, "currency", _currency(self.currency, "currency"))
        if (self.fixed_rate is None) == (self.index is None):
            raise ValueError("cashflow spec requires exactly one fixed_rate or index")
        if self.fixed_rate is not None:
            _finite(self.fixed_rate, "fixed_rate")
        if self.index is not None:
            object.__setattr__(self, "index", _text(self.index, "index"))
            if self.fixing_date is None:
                raise ValueError("floating cashflow spec requires fixing_date")
        if self.index_maturity_date is not None:
            _date(self.index_maturity_date, "index_maturity_date")
            if self.index is None:
                raise ValueError("index_maturity_date requires a floating cashflow")
        if self.index_value_date is not None:
            _date(self.index_value_date, "index_value_date")
            if (self.index is None or self.fixing_date is None
                    or self.fixing_date > self.index_value_date
                    or self.index_maturity_date is None
                    or self.index_value_date >= self.index_maturity_date):
                raise ValueError("index value/maturity dates require an ordered floating fixing")
        if self.index_accrual is not None:
            _finite(self.index_accrual, "index_accrual")
            if self.index_accrual <= 0 or self.index_value_date is None:
                raise ValueError("index accrual requires a positive named-index period")
        if self.index_day_count is not None and (
                self.index_accrual is None or not isinstance(self.index_day_count, str)
                or not self.index_day_count.strip()):
            raise ValueError("index day count requires a named-index accrual")
        if self.coupon_day_count is not None and (
                not isinstance(self.coupon_day_count, str) or not self.coupon_day_count.strip()):
            raise ValueError("coupon day count must be a non-empty string")
        _finite(self.spread, "spread")
        _finite(self.gearing, "gearing")
        if self.index is None and self.gearing != 1.0:
            raise ValueError("gearing is only defined for floating cashflows")


@dataclass(frozen=True, slots=True)
class CompiledCashflow:
    """Market-evaluated cashflow with coupon, fixing and payment discount.

    The amount is not signed until pricing: payer direction remains an
    explicit boolean, so the same contract schedule can be inspected without
    confusing notional magnitude and cashflow sign.
    """
    trade_id: str
    leg_no: int
    cashflow_no: int
    pay_date: date
    accrual_start: date
    accrual_end: date
    accrual: float
    notional: float
    coupon: float
    payer: bool
    currency: str
    discount_factor: float
    fixing_date: date | None = None
    fixing_value: float | None = None
    fx_to_base: float = 1.0
    index_value_date: date | None = None
    index_maturity_date: date | None = None
    index_accrual: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "trade_id", _text(self.trade_id, "trade_id"))
        for name in ("leg_no", "cashflow_no"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        _date(self.pay_date, "pay_date")
        _date(self.accrual_start, "accrual_start")
        _date(self.accrual_end, "accrual_end")
        if self.accrual_end <= self.accrual_start:
            raise ValueError("accrual_end must be after accrual_start")
        for name in ("accrual", "notional", "coupon", "discount_factor"):
            _finite(getattr(self, name), name)
        if self.accrual <= 0:
            raise ValueError("accrual must be positive")
        if self.notional <= 0:
            raise ValueError("notional must be positive")
        if self.discount_factor <= 0:
            raise ValueError("discount_factor must be positive")
        if not isinstance(self.payer, bool):
            raise ValueError("payer must be bool")
        ccy = _text(self.currency, "currency", upper=True)
        if len(ccy) != 3 or not ccy.isalpha():
            raise ValueError("currency must be a three-letter currency code")
        object.__setattr__(self, "currency", ccy)
        if self.fixing_date is not None:
            _date(self.fixing_date, "fixing_date")
        _positive(self.fx_to_base, "fx_to_base")
        if self.fixing_value is not None:
            _finite(self.fixing_value, "fixing_value")
        if self.index_value_date is not None:
            _date(self.index_value_date, "index_value_date")
        if self.index_maturity_date is not None:
            _date(self.index_maturity_date, "index_maturity_date")
        if self.index_accrual is not None:
            _finite(self.index_accrual, "index_accrual")
            if self.index_accrual <= 0:
                raise ValueError("index_accrual must be positive")
