"""Typed helper-cashflow report values and ORE CSV rendering."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
from ingot.reports.schema import NA, csv_report, currency, day, name, number


MARKET_CALIBRATION_CASHFLOWS_FILENAME = "todaysmarketcalibration_cashflows.csv"
MARKET_CALIBRATION_CASHFLOW_COLUMNS = (
    "MarketObjectType", "MarketObjectId", "PillarDate", "RateHelperType",
    "MdLabel", "CashflowNo", "LegNo", "PayDate", "FlowType", "Amount",
    "Currency", "Coupon", "Accrual", "AccrualStartDate", "AccrualEndDate",
    "AccruedAmount", "fixingDate", "fixingValue", "Notional",
    "DiscountFactor", "PresentValue", "FXRate(Local-Base)",
    "PresentValue(Base)", "BaseCurrency",
)


@dataclass(frozen=True, slots=True)
class CalibrationCashflow:
    """One already computed ORE TradeCashflowReportData row."""

    market_object_id: str
    pillar_date: date | None
    rate_helper_type: str
    md_label: str
    cashflow_no: int
    leg_no: int
    pay_date: date
    flow_type: str
    amount: float | None
    currency_code: str
    coupon: float | None
    accrual: float | None
    accrual_start_date: date | None
    accrual_end_date: date | None
    accrued_amount: float | None
    fixing_date: date | None
    fixing_value: float | None
    notional: float | None
    discount_factor: float | None
    present_value: float | None
    fx_rate_local_base: float | None
    present_value_base: float | None
    base_currency: str
    market_object_type: str = "yieldCurve"

    def __post_init__(self) -> None:
        if self.market_object_type not in {"yieldCurve", "inflationCurve"}:
            raise ValueError("unsupported calibration helper market object type")
        for field in ("market_object_id", "rate_helper_type", "md_label", "flow_type"):
            name(getattr(self, field), field)
        day(self.pay_date)
        if self.pillar_date is not None:
            day(self.pillar_date)
        for field in ("accrual_start_date", "accrual_end_date", "fixing_date"):
            value = getattr(self, field)
            if value is not None:
                day(value)
        for field in ("cashflow_no", "leg_no"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field} must be a nonnegative integer")
        currency(self.currency_code)
        currency(self.base_currency)
        for field in ("amount", "coupon", "accrual", "accrued_amount", "fixing_value",
                      "notional", "discount_factor", "present_value",
                      "fx_rate_local_base", "present_value_base"):
            value = getattr(self, field)
            if value is not None:
                number(value, field)
        if self.market_object_type == "inflationCurve":
            self._validate_cpi_exchange()

    def _validate_cpi_exchange(self) -> None:
        if (self.pillar_date is None or self.rate_helper_type != "ZeroCouponInflation"
                or self.cashflow_no != 1 or self.leg_no not in (0, 1)
                or self.flow_type != ("Interest", "Index")[self.leg_no]
                or any(value is not None for value in (
                    self.coupon, self.accrual, self.accrual_start_date, self.accrual_end_date,
                    self.accrued_amount,
                ))
                or (self.fixing_date is None) != (self.leg_no == 0)
                or (self.fixing_value is None) != (self.leg_no == 0)
                or (self.fixing_value is not None and self.fixing_value <= 0)
                or self.currency_code != self.base_currency or self.fx_rate_local_base != 1.0
                or self.amount is None or self.notional is None or self.notional <= 0
                or self.discount_factor is None or self.discount_factor <= 0
                or self.present_value != self.amount * self.discount_factor
                or self.present_value_base != self.present_value):
            raise ValueError("invalid zero-coupon inflation calibration cashflow")


def render_calibration_cashflows(rows: tuple[CalibrationCashflow, ...], *,
                                 required_curve_ids: tuple[str, ...],
                                 empty_curve_ids: tuple[str, ...] = ()) -> str:
    """Serialize computed helper rows with explicitly validated empty curves."""
    rows = tuple(rows)
    required_curve_ids = tuple(required_curve_ids)
    empty_curve_ids = tuple(empty_curve_ids)
    if (not required_curve_ids or len(set(required_curve_ids)) != len(required_curve_ids)
            or len(set(empty_curve_ids)) != len(empty_curve_ids)
            or not set(empty_curve_ids) <= set(required_curve_ids)
            or any(not isinstance(row, CalibrationCashflow) for row in rows)):
        raise ValueError("complete computed helper cashflows are required")
    row_ids = {row.market_object_id for row in rows}
    if row_ids & set(empty_curve_ids) or row_ids | set(empty_curve_ids) != set(required_curve_ids):
        raise ValueError("complete computed helper cashflows are required")

    def date_cell(value: date | None) -> str:
        return value.isoformat() if value is not None else NA

    def num(value: float | None, places: int = 10) -> str:
        return format(float(value), f".{places}f") if value is not None else NA

    output = []
    for row in rows:
        output.append((
            row.market_object_type, row.market_object_id, date_cell(row.pillar_date),
            row.rate_helper_type, row.md_label, str(row.cashflow_no), str(row.leg_no),
            row.pay_date.isoformat(), row.flow_type, num(row.amount), row.currency_code,
            num(row.coupon), num(row.accrual), date_cell(row.accrual_start_date),
            date_cell(row.accrual_end_date), num(row.accrued_amount),
            date_cell(row.fixing_date), num(row.fixing_value), num(row.notional, 4),
            num(row.discount_factor), num(row.present_value), num(row.fx_rate_local_base),
            num(row.present_value_base), row.base_currency,
        ))
    return csv_report(MARKET_CALIBRATION_CASHFLOW_COLUMNS, output)


def combine_calibration_reports(reports: tuple[str, ...], columns: tuple[str, ...]) -> str:
    """Combine already rendered calibration sections with one native schema."""
    rows: list[tuple[str, ...]] = []
    header = "#" + ",".join(columns)
    for report in reports:
        lines = report.splitlines()
        if not lines or lines[0] != header:
            raise ValueError("report CSV header differs from the requested combined schema")
        rows.extend(tuple(row) for row in csv.reader(lines[1:]))
    return csv_report(columns, rows)
