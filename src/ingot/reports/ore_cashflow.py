"""Typed ORE cashflow rows and the shared CSV report writer."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum
from math import isfinite
from typing import Iterable

from ingot.cashflows.swap_accrual import signed_swap_coupon_accrual
from ingot.domain import EvaluatedFXForward, FXForward, PricedCashflow, Swap, ValuationContext
from ingot.reports.ore_csv_schema import FLOW_COLUMNS, NA, _csv


class OreCashflowNumberFormat(Enum):
    """Existing numeric conventions used by supported ORE cashflow reports."""

    SOURCE_FIXED = "source_fixed"
    SOURCE_SIGNIFICANT = "source_significant"
    CORE = "core"


@dataclass(frozen=True, slots=True)
class OreCashflowReportRow:
    """One valued flow in the ORE cashflow report schema.

    Product adapters supply already-computed local values and, when known,
    explicit local-to-base conversion and base value. The writer performs no
    pricing, FX lookup, or currency inference.
    """

    trade_id: str
    trade_type: str
    cashflow_no: int
    leg_no: int
    payment_date: date
    flow_type: str
    amount: float
    currency: str
    coupon: float | None
    accrual: float | None
    accrual_start: date | None
    accrual_end: date | None
    accrued_amount: float | None
    fixing_date: date | None
    fixing_value: float | None
    notional: float | None
    discount_factor: float
    present_value: float
    fx_rate_local_to_base: float | None
    present_value_base: float | None
    base_currency: str
    floor_strike: float | None = None
    cap_strike: float | None = None
    floor_volatility: float | None = None
    cap_volatility: float | None = None
    effective_floor_volatility: float | None = None
    effective_cap_volatility: float | None = None

    def __post_init__(self) -> None:
        if (not self.trade_id or not self.trade_type or self.cashflow_no < 1 or self.leg_no < 0
                or not self.currency or not self.base_currency or not self.flow_type):
            raise ValueError("ORE cashflow report identity and currencies must be explicit")
        dates = (self.payment_date, self.accrual_start, self.accrual_end, self.fixing_date)
        if (isinstance(self.payment_date, datetime) or not isinstance(self.payment_date, date)
                or any(value is not None
                       and (isinstance(value, datetime) or not isinstance(value, date))
                       for value in dates[1:])):
            raise ValueError("ORE cashflow report dates must be calendar dates")
        numeric = (
            self.amount, self.coupon, self.accrual, self.accrued_amount,
            self.fixing_value, self.notional, self.discount_factor, self.present_value,
            self.fx_rate_local_to_base, self.present_value_base, self.floor_strike,
            self.cap_strike, self.floor_volatility, self.cap_volatility,
            self.effective_floor_volatility, self.effective_cap_volatility,
        )
        if any(value is not None and not isfinite(float(value)) for value in numeric):
            raise ValueError("ORE cashflow report numbers must be finite")
        if (self.fx_rate_local_to_base is None) != (self.present_value_base is None):
            raise ValueError("ORE cashflow base FX and base present value must be supplied together")
        if self.fx_rate_local_to_base is not None and self.fx_rate_local_to_base <= 0:
            raise ValueError("ORE cashflow local-to-base FX rate must be positive")


def swap_cashflow_row(
    priced: PricedCashflow, trade: Swap, context: ValuationContext,
) -> OreCashflowReportRow:
    """Map a priced swap coupon to the shared ORE detail row."""
    flow = priced.flow
    leg = trade.legs[flow.leg_no]
    is_projected = (leg.leg_type == "float" and
                    flow.fixing_date is not None and flow.fixing_date > context.asof)
    return OreCashflowReportRow(
        trade_id=flow.trade_id, trade_type="Swap", cashflow_no=flow.cashflow_no,
        leg_no=flow.leg_no, payment_date=flow.pay_date,
        flow_type="InterestProjected" if is_projected else "Interest",
        amount=priced.amount, currency=flow.currency, coupon=flow.coupon,
        accrual=flow.accrual, accrual_start=flow.accrual_start,
        accrual_end=flow.accrual_end,
        accrued_amount=signed_swap_coupon_accrual(flow, leg, context.asof),
        fixing_date=flow.fixing_date, fixing_value=flow.fixing_value,
        notional=flow.notional, discount_factor=flow.discount_factor,
        present_value=priced.present_value,
        fx_rate_local_to_base=flow.fx_to_base,
        present_value_base=(priced.present_value if priced.present_value_base is None
                            and flow.currency == context.base_currency
                            else priced.present_value_base),
        base_currency=context.base_currency,
    )


def fx_forward_cashflow_rows(
    trade: FXForward, evaluated: EvaluatedFXForward, base_currency: str,
) -> tuple[OreCashflowReportRow, OreCashflowReportRow]:
    """Build both physical settlement rows from evaluated pricing-market values."""
    if (not isinstance(trade, FXForward) or not isinstance(evaluated, EvaluatedFXForward)
            or trade.trade_id != evaluated.trade_id or evaluated.maturity is None):
        raise ValueError("matching evaluated physical FX forward is required")
    if trade.settlement != "Physical":
        raise ValueError("cash-settled FX-forward cashflow rows are not supported")
    bought = OreCashflowReportRow(
        trade.trade_id, "FxForward", 1, 0, evaluated.maturity, "Notional",
        trade.bought_amount, trade.bought_currency, None, None, None, None,
        None, None, None, None, evaluated.bought_discount_factor,
        trade.bought_amount * evaluated.bought_discount_factor,
        evaluated.bought_fx_to_base,
        trade.bought_amount * evaluated.bought_discount_factor * evaluated.bought_fx_to_base,
        base_currency,
    )
    sold_amount = -trade.sold_amount
    sold = OreCashflowReportRow(
        trade.trade_id, "FxForward", 1, 1, evaluated.maturity, "Notional",
        sold_amount, trade.sold_currency, None, None, None, None,
        None, None, None, None, evaluated.sold_discount_factor,
        sold_amount * evaluated.sold_discount_factor, evaluated.sold_fx_to_base,
        sold_amount * evaluated.sold_discount_factor * evaluated.sold_fx_to_base,
        base_currency,
    )
    return bought, sold


_NUMERIC_FIELDS = (
    "Amount", "Coupon", "Accrual", "AccruedAmount", "fixingValue", "Notional",
    "DiscountFactor", "PresentValue", "FXRate(Local-Base)", "PresentValue(Base)",
    "FloorStrike", "CapStrike", "FloorVolatility", "CapVolatility",
    "EffectiveFloorVolatility", "EffectiveCapVolatility",
)


def _number(value: float | None, field: str, style: OreCashflowNumberFormat,
            na_string: str) -> str:
    if value is None:
        return na_string
    if style is OreCashflowNumberFormat.SOURCE_FIXED:
        places = 4 if field in {"Amount", "AccruedAmount", "Notional"} else 10
        return format(float(value), f".{places}f")
    if style is OreCashflowNumberFormat.SOURCE_SIGNIFICANT:
        # The pinned swaption mapper used Python's float text for fixingValue,
        # while the other numeric columns used 15 significant digits.
        if field == "fixingValue":
            return str(float(value))
        return format(float(value), ".15g")
    if field == "Amount":
        return format(float(value), ".4f")
    if field == "AccruedAmount" and value == 0:
        return "0"
    return format(float(value), ".15g")


def render_ore_cashflow_report(
    rows: Iterable[OreCashflowReportRow],
    *,
    number_format: OreCashflowNumberFormat,
    delimiter: str = ",",
    na_string: str = NA,
) -> str:
    """Render typed rows using the ORE cashflow column order and null marker."""
    if not isinstance(number_format, OreCashflowNumberFormat):
        raise TypeError("an explicit supported ORE cashflow number format is required")
    output: list[dict[str, object]] = []
    for row in rows:
        if not isinstance(row, OreCashflowReportRow):
            raise TypeError("ORE cashflow reports require typed valued rows")
        values: dict[str, object] = {
            "#TradeId": row.trade_id,
            "Type": row.trade_type,
            "CashflowNo": row.cashflow_no,
            "LegNo": row.leg_no,
            "PayDate": row.payment_date.isoformat(),
            "FlowType": row.flow_type,
            "Amount": row.amount,
            "Currency": row.currency,
            "Coupon": row.coupon,
            "Accrual": row.accrual,
            "AccrualStartDate": row.accrual_start.isoformat() if row.accrual_start else None,
            "AccrualEndDate": row.accrual_end.isoformat() if row.accrual_end else None,
            "AccruedAmount": row.accrued_amount,
            "fixingDate": row.fixing_date.isoformat() if row.fixing_date else None,
            "fixingValue": row.fixing_value,
            "Notional": row.notional,
            "DiscountFactor": row.discount_factor,
            "PresentValue": row.present_value,
            "FXRate(Local-Base)": row.fx_rate_local_to_base,
            "PresentValue(Base)": row.present_value_base,
            "BaseCurrency": row.base_currency,
            "FloorStrike": row.floor_strike,
            "CapStrike": row.cap_strike,
            "FloorVolatility": row.floor_volatility,
            "CapVolatility": row.cap_volatility,
            "EffectiveFloorVolatility": row.effective_floor_volatility,
            "EffectiveCapVolatility": row.effective_cap_volatility,
        }
        output.append({
            name: _number(value, name, number_format, na_string) if name in _NUMERIC_FIELDS else
            (na_string if value is None else value)
            for name, value in values.items()
        })
    return _csv(FLOW_COLUMNS, output, delimiter=delimiter)
