"""Validated, immutable value objects used by the INGOT engine.

This module deliberately contains no market-library or file-format code.  It
defines the small shared contract between the adapter, market, pricing and
reporting layers.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite
from pathlib import Path


def _text(value: str, field: str, *, upper: bool = False) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    value = value.strip()
    return value.upper() if upper else value


def _date(value: date, field: str) -> None:
    if not isinstance(value, date) or isinstance(value, datetime):
        raise ValueError(f"{field} must be a calendar date")


def _finite(value: float, field: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{field} must be a finite number")


@dataclass(frozen=True, slots=True)
class ValuationContext:
    asof: date
    base_currency: str

    def __post_init__(self) -> None:
        _date(self.asof, "asof")
        ccy = _text(self.base_currency, "base_currency", upper=True)
        if len(ccy) != 3 or not ccy.isalpha():
            raise ValueError("base_currency must be a three-letter currency code")
        object.__setattr__(self, "base_currency", ccy)


@dataclass(frozen=True, slots=True)
class SwapLeg:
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


@dataclass(frozen=True, slots=True)
class Swap:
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
class RunRequest:
    context: ValuationContext
    portfolio: tuple[Swap, ...]
    input_dir: Path
    output_dir: Path
    market_data_file: Path
    fixing_data_file: Path | None
    curve_config_file: Path
    conventions_file: Path
    market_config_file: Path
    market_configuration: str
    reports: dict[str, str]

    def __post_init__(self) -> None:
        if not isinstance(self.context, ValuationContext):
            raise ValueError("context must be a ValuationContext")
        portfolio = tuple(self.portfolio)
        if any(not isinstance(trade, Swap) for trade in portfolio):
            raise ValueError("portfolio must contain Swap values")
        ids = [trade.trade_id for trade in portfolio]
        if len(ids) != len(set(ids)):
            raise ValueError("trade_id values must be unique in a portfolio")
        object.__setattr__(self, "portfolio", portfolio)
        for name in ("input_dir", "output_dir", "market_data_file", "curve_config_file", "conventions_file", "market_config_file"):
            value = getattr(self, name)
            if not isinstance(value, Path):
                object.__setattr__(self, name, Path(value))
        if self.fixing_data_file is not None and not isinstance(self.fixing_data_file, Path):
            object.__setattr__(self, "fixing_data_file", Path(self.fixing_data_file))
        object.__setattr__(self, "market_configuration", _text(self.market_configuration, "market_configuration"))
        if not isinstance(self.reports, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in self.reports.items()):
            raise ValueError("reports must map string report names to string output paths")
        object.__setattr__(self, "reports", dict(self.reports))


@dataclass(frozen=True, slots=True)
class CompiledCashflow:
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
        if self.fixing_value is not None:
            _finite(self.fixing_value, "fixing_value")


@dataclass(frozen=True, slots=True)
class PricedCashflow:
    flow: CompiledCashflow
    amount: float
    present_value: float

    def __post_init__(self) -> None:
        if not isinstance(self.flow, CompiledCashflow):
            raise ValueError("flow must be a CompiledCashflow")
        _finite(self.amount, "amount")
        _finite(self.present_value, "present_value")


@dataclass(frozen=True, slots=True)
class PricingResult:
    context: ValuationContext
    trades: tuple[Swap, ...]
    cashflows: tuple[PricedCashflow, ...]
    npvs: dict[str, float]

    def __post_init__(self) -> None:
        if not isinstance(self.context, ValuationContext):
            raise ValueError("context must be a ValuationContext")
        trades, flows = tuple(self.trades), tuple(self.cashflows)
        if any(not isinstance(t, Swap) for t in trades):
            raise ValueError("trades must contain Swap values")
        if any(not isinstance(f, PricedCashflow) for f in flows):
            raise ValueError("cashflows must contain PricedCashflow values")
        if not isinstance(self.npvs, dict):
            raise ValueError("npvs must be a dict")
        for trade_id, npv in self.npvs.items():
            _text(trade_id, "trade_id")
            _finite(npv, f"npvs[{trade_id!r}]")
        object.__setattr__(self, "trades", trades)
        object.__setattr__(self, "cashflows", flows)
        object.__setattr__(self, "npvs", dict(self.npvs))
