"""Validated immutable INGOT domain values."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite
from pathlib import Path
from .cashflows import CompiledCashflow
from .context import ValuationContext
from .trades import CapFloorTrade, FXForward, FXSwap, Swap, Trade
from .validation import _currency, _date, _finite, _positive, _text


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
    # Direct traded cross (sold units per bought unit), independent of
    # reporting conversions. For pair-only evaluations the ratio suffices.
    bought_fx_to_sold: float | None = None
    cash_fixing_forward: float | None = None

    @property
    def traded_fx_spot(self) -> float:
        return (self.bought_fx_to_base / self.sold_fx_to_base
                if self.bought_fx_to_sold is None else self.bought_fx_to_sold)

    def __post_init__(self) -> None:
        object.__setattr__(self, "trade_id", _text(self.trade_id, "trade_id"))
        for name in ("bought_discount_factor", "sold_discount_factor",
                     "bought_fx_to_base", "sold_fx_to_base", "notional"):
            _positive(getattr(self, name), name)
        for name in ("npv_currency", "notional_currency"):
            object.__setattr__(self, name, _currency(getattr(self, name), name))
        if self.bought_fx_to_sold is not None:
            _positive(self.bought_fx_to_sold, "bought_fx_to_sold")
        if self.cash_fixing_forward is not None:
            _positive(self.cash_fixing_forward, "cash_fixing_forward")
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
class FXSwapLegValuation:
    """Component valuation retained under its parent FX swap ID."""
    trade_id: str
    leg: str
    valuation: TradeValuation

    def __post_init__(self) -> None:
        object.__setattr__(self, "trade_id", _text(self.trade_id, "trade_id"))
        leg = _text(self.leg, "leg").lower()
        if leg not in {"near", "far"}:
            raise ValueError("FX swap leg must be near or far")
        object.__setattr__(self, "leg", leg)
        if not isinstance(self.valuation, TradeValuation):
            raise ValueError("FX swap component must be a TradeValuation")


@dataclass(frozen=True, slots=True)
class FXSwapCashflow:
    """One signed native FXSwap principal flow for report and lifecycle detail."""
    trade_id: str
    leg_no: int
    payment_date: date
    currency: str
    amount: float
    discount_factor: float
    present_value: float
    fx_rate_local_to_base: float
    present_value_base: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "trade_id", _text(self.trade_id, "trade_id"))
        if isinstance(self.leg_no, bool) or not isinstance(self.leg_no, int) or self.leg_no not in range(4):
            raise ValueError("FX swap cashflow leg_no must be between zero and three")
        _date(self.payment_date, "payment_date")
        object.__setattr__(self, "currency", _currency(self.currency, "currency"))
        for name in ("amount", "present_value", "present_value_base"):
            _finite(getattr(self, name), name)
        for name in ("discount_factor", "fx_rate_local_to_base"):
            _positive(getattr(self, name), name)


@dataclass(frozen=True, slots=True)
class PricingResult:
    """Immutable typed outputs before CSV formatting or external comparison."""
    context: ValuationContext
    trades: tuple[Trade, ...]
    cashflows: tuple[PricedCashflow, ...]
    npvs: dict[str, float]
    valuations: tuple[TradeValuation, ...] = ()
    capfloor_valuations: tuple[object, ...] = ()
    fx_swap_legs: tuple[FXSwapLegValuation, ...] = ()
    fx_swap_cashflows: tuple[FXSwapCashflow, ...] = ()
    evaluated_fx_forwards: tuple[EvaluatedFXForward, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.context, ValuationContext):
            raise ValueError("context must be a ValuationContext")
        trades, flows = tuple(self.trades), tuple(self.cashflows)
        if any(not isinstance(t, (Swap, FXForward, FXSwap, CapFloorTrade)) for t in trades):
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
        fx_swap_legs = tuple(self.fx_swap_legs)
        if any(not isinstance(value, FXSwapLegValuation) for value in fx_swap_legs):
            raise ValueError("fx_swap_legs must contain FXSwapLegValuation values")
        swap_ids = {trade.trade_id for trade in trades if isinstance(trade, FXSwap)}
        if any(value.trade_id not in swap_ids for value in fx_swap_legs):
            raise ValueError("FX swap component valuation refers to unknown parent trade")
        if len({(value.trade_id, value.leg) for value in fx_swap_legs}) != len(fx_swap_legs):
            raise ValueError("duplicate FX swap component valuation")
        object.__setattr__(self, "fx_swap_legs", fx_swap_legs)
        fx_swap_cashflows = tuple(self.fx_swap_cashflows)
        if any(not isinstance(value, FXSwapCashflow) for value in fx_swap_cashflows):
            raise ValueError("fx_swap_cashflows must contain FXSwapCashflow values")
        if any(value.trade_id not in swap_ids for value in fx_swap_cashflows):
            raise ValueError("FX swap cashflow refers to unknown parent trade")
        if len({(value.trade_id, value.leg_no) for value in fx_swap_cashflows}) != len(fx_swap_cashflows):
            raise ValueError("duplicate FX swap cashflow leg")
        object.__setattr__(self, "fx_swap_cashflows", fx_swap_cashflows)
        forwards = tuple(self.evaluated_fx_forwards)
        if forwards:
            ids = {t.trade_id for t in trades if isinstance(t, FXForward) and t.settlement == "Physical"}
            if (any(not isinstance(row, EvaluatedFXForward) for row in forwards)
                    or len(forwards) != len(ids) or {row.trade_id for row in forwards} != ids):
                raise ValueError("FX cashflow valuations must cover each physical forward once")
        object.__setattr__(self, "evaluated_fx_forwards", forwards)
