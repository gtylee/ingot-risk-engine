"""ORE row schemas for the bounded MinimalSetup deterministic report set."""
from __future__ import annotations

from ingot.reports.curves import CurveReportValues, render_curves_csv
from ingot.reports.schema import csv_report


_NPV_COLUMNS = (
    "TradeId", "TradeType", "Maturity", "MaturityTime", "NPV",
    "NpvCurrency", "NPV(Base)", "BaseCurrency", "Notional",
    "NotionalCurrency", "Notional(Base)", "NettingSet", "CounterParty",
)
_FLOW_COLUMNS = (
    "TradeId", "Type", "CashflowNo", "LegNo", "PayDate", "FlowType",
    "Amount", "Currency", "Coupon", "Accrual", "AccrualStartDate",
    "AccrualEndDate", "AccruedAmount", "fixingDate", "fixingValue",
    "Notional", "DiscountFactor", "PresentValue", "FXRate(Local-Base)",
    "PresentValue(Base)", "BaseCurrency", "FloorStrike", "CapStrike",
    "FloorVolatility", "CapVolatility", "EffectiveFloorVolatility",
    "EffectiveCapVolatility",
)


def render_minimal_setup_npv(row: tuple[str, ...]) -> str:
    """Render one fully computed NPV row supplied by the source adapter."""
    return csv_report(_NPV_COLUMNS, [row])


def render_minimal_setup_flows(rows: tuple[tuple[str, ...], ...]) -> str:
    """Render computed cash-flow rows supplied by the source adapter."""
    return csv_report(_FLOW_COLUMNS, list(rows))


def render_minimal_setup_curves(report: CurveReportValues) -> str:
    """Render curve values selected and sampled by the source adapter."""
    return render_curves_csv(report)
