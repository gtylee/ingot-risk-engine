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
    """As-of date and reporting base currency shared by a valuation run."""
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


def _currency(value: str, field: str) -> str:
    ccy = _text(value, field, upper=True)
    if len(ccy) != 3 or not ccy.isascii() or not ccy.isalpha():
        raise ValueError(f"{field} must be a three-letter currency code")
    return ccy


def _positive(value: float, field: str) -> None:
    _finite(value, field)
    if value <= 0:
        raise ValueError(f"{field} must be positive")


@dataclass(frozen=True, slots=True)
class FXForward:
    """Deliverable exchange: buy one amount/currency and sell another at date."""
    trade_id: str
    counterparty: str
    netting_set: str
    maturity: date
    bought_currency: str
    bought_amount: float
    sold_currency: str
    sold_amount: float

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


Trade = Swap | FXForward | CapFloorTrade


@dataclass(frozen=True, slots=True)
class RunRequest:
    """Resolved raw-input paths and typed portfolio for one engine invocation.

    Paths are data for the adapter/market/report boundaries; pure pricing code
    consumes the typed context and evaluated instruments instead.
    """
    context: ValuationContext
    portfolio: tuple[Trade, ...]
    input_dir: Path
    output_dir: Path
    market_data_file: Path
    fixing_data_file: Path | None
    curve_config_file: Path
    conventions_file: Path
    market_config_file: Path
    market_configuration: str
    reports: dict[str, str]
    imply_todays_fixings: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.context, ValuationContext):
            raise ValueError("context must be a ValuationContext")
        portfolio = tuple(self.portfolio)
        if any(not isinstance(trade, (Swap, FXForward, CapFloorTrade)) for trade in portfolio):
            raise ValueError("portfolio must contain supported Trade values")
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
        if not isinstance(self.imply_todays_fixings, bool):
            raise ValueError("imply_todays_fixings must be bool")
        if any(isinstance(trade, FXForward) for trade in portfolio) and any(
            "cashflow" in name.lower() or "cashflow" in path.lower()
            for name, path in self.reports.items()
        ):
            raise ValueError("cashflow reporting for FX forwards is not yet supported")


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
        _finite(self.spread, "spread")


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


@dataclass(frozen=True, slots=True)
class EvaluatedFXForward:
    """Explicit curve/FX inputs needed to value a deliverable FX forward."""
    trade_id: str
    bought_discount_factor: float
    sold_discount_factor: float
    bought_fx_to_base: float
    sold_fx_to_base: float
    npv_currency: str
    notional_currency: str
    notional: float
    maturity: date | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "trade_id", _text(self.trade_id, "trade_id"))
        for name in ("bought_discount_factor", "sold_discount_factor",
                     "bought_fx_to_base", "sold_fx_to_base", "notional"):
            _positive(getattr(self, name), name)
        for name in ("npv_currency", "notional_currency"):
            object.__setattr__(self, name, _currency(getattr(self, name), name))
        if self.maturity is not None:
            _date(self.maturity, "maturity")


@dataclass(frozen=True, slots=True)
class TradeValuation:
    """Local and base-currency valuation with explicit notional and maturity."""
    trade_id: str
    npv_local: float
    npv_currency: str
    npv_base: float
    notional: float
    notional_currency: str
    notional_base: float
    maturity: date

    def __post_init__(self) -> None:
        object.__setattr__(self, "trade_id", _text(self.trade_id, "trade_id"))
        _date(self.maturity, "maturity")
        for name in ("npv_local", "npv_base"):
            _finite(getattr(self, name), name)
        for name in ("notional", "notional_base"):
            _positive(getattr(self, name), name)
        for name in ("npv_currency", "notional_currency"):
            object.__setattr__(self, name, _currency(getattr(self, name), name))


@dataclass(frozen=True, slots=True)
class PricedCashflow:
    """Signed amount and local/base present values for one compiled coupon."""
    flow: CompiledCashflow
    amount: float
    present_value: float
    present_value_base: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.flow, CompiledCashflow):
            raise ValueError("flow must be a CompiledCashflow")
        _finite(self.amount, "amount")
        _finite(self.present_value, "present_value")
        if self.present_value_base is not None:
            _finite(self.present_value_base, "present_value_base")


@dataclass(frozen=True, slots=True)
class PricingResult:
    """Immutable typed outputs before CSV formatting or external comparison."""
    context: ValuationContext
    trades: tuple[Trade, ...]
    cashflows: tuple[PricedCashflow, ...]
    npvs: dict[str, float]
    valuations: tuple[TradeValuation, ...] = ()
    capfloor_valuations: tuple[object, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.context, ValuationContext):
            raise ValueError("context must be a ValuationContext")
        trades, flows = tuple(self.trades), tuple(self.cashflows)
        if any(not isinstance(t, (Swap, FXForward, CapFloorTrade)) for t in trades):
            raise ValueError("trades must contain supported Trade values")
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
        valuations = tuple(self.valuations)
        if any(not isinstance(v, TradeValuation) for v in valuations):
            raise ValueError("valuations must contain TradeValuation values")
        if valuations and {v.trade_id for v in valuations} != {t.trade_id for t in trades}:
            raise ValueError("valuations must cover all trades")
        if len({v.trade_id for v in valuations}) != len(valuations):
            raise ValueError("duplicate trade valuation")
        object.__setattr__(self, "valuations", valuations)
        capfloor_valuations = tuple(self.capfloor_valuations)
        trade_ids = {t.trade_id for t in trades}
        if any(getattr(v, "trade_id", None) not in trade_ids for v in capfloor_valuations):
            raise ValueError("cap/floor valuation refers to unknown trade")
        if len({v.trade_id for v in capfloor_valuations}) != len(capfloor_valuations):
            raise ValueError("duplicate cap/floor valuation")
        object.__setattr__(self, "capfloor_valuations", capfloor_valuations)
