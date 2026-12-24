"""Shared names and formatting for ORE NPV and cash-flow CSV reports."""
from __future__ import annotations

import csv
import io
from calendar import isleap
from datetime import date


NPV_COLUMNS = (
    "#TradeId", "TradeType", "Maturity", "MaturityTime", "NPV",
    "NpvCurrency", "NPV(Base)", "BaseCurrency", "Notional",
    "NotionalCurrency", "Notional(Base)", "NettingSet", "CounterParty",
)
FLOW_COLUMNS = (
    "#TradeId", "Type", "CashflowNo", "LegNo", "PayDate", "FlowType",
    "Amount", "Currency", "Coupon", "Accrual", "AccrualStartDate",
    "AccrualEndDate", "AccruedAmount", "fixingDate", "fixingValue",
    "Notional", "DiscountFactor", "PresentValue", "FXRate(Local-Base)",
    "PresentValue(Base)", "BaseCurrency", "FloorStrike", "CapStrike",
    "FloorVolatility", "CapVolatility",
    "EffectiveFloorVolatility", "EffectiveCapVolatility",
)
NA = "#N/A"


def _num(value: float) -> str:
    return format(float(value), ".15g")


def _maturity_time(start: date, end: date) -> float:
    """Actual/Actual (ISDA) maturity coordinate used in the ORE NPV report."""
    if end < start:
        return -_maturity_time(end, start)
    fraction = 0.0
    while start.year < end.year:
        boundary = date(start.year + 1, 1, 1)
        fraction += (boundary - start).days / (366 if isleap(start.year) else 365)
        start = boundary
    return fraction + (end - start).days / (366 if isleap(start.year) else 365)


def _csv(columns: tuple[str, ...], rows: list[dict[str, object]], *,
         delimiter: str = ",") -> str:
    if len(delimiter) != 1 or delimiter in {'"', "\\", "\r", "\n"}:
        raise ValueError("ORE CSV delimiter must be one CSV-safe character")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="raise",
                            lineterminator="\n", delimiter=delimiter)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()
