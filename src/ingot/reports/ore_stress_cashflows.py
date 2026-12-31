"""Serialize matched ORE cashflows for the BASE and each stress scenario."""
from __future__ import annotations

import csv
from io import StringIO
from typing import Sequence

from ingot.reports.ore_cashflow import OreCashflowReportRow
from ingot.reports.ore_csv_schema import NA

_FIELDS = (
    ("Amount", "amount", None, True),
    ("Currency", "currency"),
    ("Coupon", "coupon", 10, True),
    ("Accrual", "accrual", 10),
    ("AccrualStartDate", "accrual_start"),
    ("AccrualEndDate", "accrual_end"),
    ("AccruedAmount", "accrued_amount", 4, True),
    ("fixingDate", "fixing_date"),
    ("fixingValue", "fixing_value", 10, True),
    ("Notional", "notional", 4, True),
    ("DiscountFactor", "discount_factor", 10, False),
    ("PresentValue", "present_value", 10, True),
    ("FXRate(Local-Base)", "fx_rate_local_to_base", 10, False),
    ("PresentValue(Base)", "present_value_base", 10, True),
    ("BaseCurrency", "base_currency"),
    ("FloorStrike", "floor_strike", 6),
    ("CapStrike", "cap_strike", 6),
    ("FloorVolatility", "floor_volatility", 6, False),
    ("CapVolatility", "cap_volatility", 6, False),
    ("EffectiveFloorVolatility", "effective_floor_volatility", 6, False),
    ("EffectiveCapVolatility", "effective_cap_volatility", 6, False),
)
_IDENTITY = ("#TradeId", "ScenarioLabel", "Type", "CashflowNo", "LegNo", "PayDate", "FlowType")


def _columns(field):
    name = field[0]
    if len(field) < 4:
        return (name,)
    names = (f"{name}_Base", f"{name}_Scen")
    return (*names, f"{name}_Diff") if field[3] else names


def _number(value, places):
    return NA if value is None else f"{value:.{places}f}"


def _details(before, after, precision):
    for name, attr, *settings in _FIELDS:
        left = getattr(before, attr)
        right = getattr(after, attr)
        if not settings or len(settings) == 1:
            if left != right:
                raise ValueError(f"stress cashflow changed a fixed field: {name}")
            yield _number(left, settings[0]) if settings else NA if left is None else left
            continue
        places, with_diff = settings
        places = precision if places is None else places
        yield _number(left, places)
        yield _number(right, places)
        if with_diff:
            yield _number(right - left if left is not None and right is not None else None, places)


def render_stress_cashflows(
    scenarios: Sequence[tuple[str, Sequence[OreCashflowReportRow]]], *, precision: int,
) -> str:
    buffer = StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow((*_IDENTITY, *(column for field in _FIELDS for column in _columns(field))))
    keyed = []
    for label, rows in scenarios:
        values = {(row.trade_id, row.leg_no, row.cashflow_no): row for row in rows}
        if len(values) != len(rows) or (keyed and values.keys() != keyed[0][1].keys()):
            raise ValueError("stress cashflow keys differ from BASE")
        keyed.append((label, values))
    base = keyed[0][1]
    for trade_id in sorted({key[0] for key in base}):
        keys = sorted(key for key in base if key[0] == trade_id)
        for label, values in keyed:
            for key in keys:
                before, after = base[key], values[key]
                if (before.payment_date, before.trade_type, before.flow_type) != (
                        after.payment_date, after.trade_type, after.flow_type):
                    raise ValueError("stress cashflow lifecycle differs from BASE")
                writer.writerow((trade_id, label, before.trade_type, before.cashflow_no, before.leg_no,
                                 before.payment_date, before.flow_type, *_details(before, after, precision)))
    return buffer.getvalue()
