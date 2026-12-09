"""Cap/floor optionlet contracts and immutable valuation rows."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date
from math import isfinite
from ingot.conventions.indices import IndexOverrideSpec, resolve_index
from ingot.errors import UnsupportedInputError
from .conventions import _day_counter, _period, _qldate


@dataclass(frozen=True, slots=True)
class CapFloorOptionlet:
    fixing_date: date
    pay_date: date
    coupon_start: date
    coupon_end: date
    index_accrual: float
    coupon_accrual: float
    notional: float
    strike: float
    gearing: float = 1.0
    spread: float = 0.0
    fixing_value: float | None = None
    quote_ids: tuple[str, ...] = ()
    first_fixing_date: date | None = None

    def __post_init__(self) -> None:
        for field in ("fixing_date", "pay_date", "coupon_start", "coupon_end"):
            _qldate(getattr(self, field))
        if self.first_fixing_date is not None:
            _qldate(self.first_fixing_date)
            if self.first_fixing_date > self.fixing_date:
                raise ValueError("overnight first fixing must not follow last fixing")
        if self.coupon_end <= self.coupon_start or self.pay_date < self.coupon_end:
            raise ValueError("invalid cap/floor coupon dates")
        for name in ("index_accrual", "coupon_accrual", "notional"):
            x = getattr(self, name)
            if not isfinite(x) or x <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("strike", "gearing", "spread"):
            if not isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.gearing == 0:
            raise UnsupportedInputError("zero gearing cap/floor optionlets are unsupported")
        if self.fixing_value is not None and not isfinite(self.fixing_value):
            raise ValueError("fixing_value must be finite")


@dataclass(frozen=True, slots=True)
class CapFloorContract:
    trade_id: str
    currency: str
    index: str
    option_type: str
    position: float
    optionlets: tuple[CapFloorOptionlet, ...]
    index_day_count: str
    coupon_day_count: str
    index_period: str
    index_override: IndexOverrideSpec | None = None
    fixing_days: int = 2

    def __post_init__(self) -> None:
        for field in ("trade_id", "currency", "index", "option_type"):
            if not isinstance(getattr(self, field), str) or not getattr(self, field).strip():
                raise ValueError(f"{field} must be non-empty")
        if self.option_type.strip().lower() not in {"cap", "floor"}:
            raise UnsupportedInputError("only caps and floors are supported")
        if not isfinite(self.position) or self.position == 0:
            raise ValueError("position must be finite and non-zero")
        rows = tuple(self.optionlets)
        if not rows or any(not isinstance(row, CapFloorOptionlet) for row in rows):
            raise ValueError("optionlets must contain at least one CapFloorOptionlet")
        object.__setattr__(self, "optionlets", rows)
        object.__setattr__(self, "currency", self.currency.upper())
        object.__setattr__(self, "index", self.index.upper())
        for field in ("index_day_count", "coupon_day_count", "index_period"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} must be non-empty")
            object.__setattr__(self, field, value.strip())
        _day_counter(self.index_day_count)
        _day_counter(self.coupon_day_count)
        period = _period(self.index_period)
        if rows[0].first_fixing_date is not None:
            if (not all(r.first_fixing_date is not None for r in rows)
                    or not resolve_index(self.index).overnight or self.index_override is not None):
                raise UnsupportedInputError("overnight cap/floor requires one explicit overnight index and fixing geometry")
        else:
            index_suffix = self.index.rsplit("-", 1)[-1]
            if any(r.first_fixing_date is not None for r in rows) or period != _period(index_suffix):
                raise UnsupportedInputError(
                    f"contract index period {self.index_period} does not match index {self.index}")
        if self.currency != self.index[:3]:
            raise UnsupportedInputError("cap/floor currency must match index currency")
        if self.index_override is not None and self.index_override.identifier != self.index:
            raise UnsupportedInputError("cap/floor index override does not match resolved index")
        if isinstance(self.fixing_days, bool) or not isinstance(self.fixing_days, int) or self.fixing_days < 0:
            raise ValueError("cap/floor fixing days must be a nonnegative integer")
        object.__setattr__(self, "option_type", self.option_type.lower())

    @property
    def overnight(self):
        return self.optionlets[0].first_fixing_date is not None


@dataclass(frozen=True, slots=True)
class CapFloorOptionletValue:
    fixing_date: date
    forward: float
    volatility: float
    option_rate: float
    amount: float
    discount_factor: float
    present_value: float
    quote_ids: tuple[str, ...]
    optionlet_no: int = 0
    position: float = 1.0
    pay_date: date | None = None
    coupon_start: date | None = None
    coupon_end: date | None = None
    coupon_accrual: float | None = None
    index_accrual: float | None = None
    notional: float | None = None
    strike: float | None = None
    fixing_value: float | None = None
    effective_volatility: float | None = None
    accrued_amount: float = 0.0


@dataclass(frozen=True, slots=True)
class CapFloorValuation:
    trade_id: str
    currency: str
    npv_local: float
    npv_base: float
    optionlets: tuple[CapFloorOptionletValue, ...]
    fx_to_base: float
