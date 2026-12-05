"""Raw MinimalSetup calibration manifest and native helper-cashflow schema."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Mapping
from xml.etree import ElementTree as ET

from ingot.reports.schema import NA, csv_report, currency, day, name, number
from ingot.reports.market_calibration_vols import VolatilityCalibrationObject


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
class MinimalCalibrationManifest:
    yield_curve_ids: tuple[str, ...]
    fx_vol_ids: tuple[str, ...]
    ir_vol_ids: tuple[str, ...]

    @classmethod
    def from_raw_todaysmarket(cls, xml: bytes | str) -> MinimalCalibrationManifest:
        root = ET.fromstring(xml)
        if root.tag != "TodaysMarket":
            raise ValueError("expected raw TodaysMarket XML")
        def specs(section: str, tag: str) -> tuple[str, ...]:
            node = root.find(f"./{section}[@id='default']")
            if node is None:
                raise ValueError(f"required {section} mapping is missing")
            values = tuple((child.text or "").strip() for child in node)
            if any(child.tag != tag for child in node) or any(not value for value in values):
                raise ValueError(f"invalid {section} market mapping")
            return values
        yield_specs = (specs("DiscountingCurves", "DiscountingCurve")
                       + specs("YieldCurves", "YieldCurve")
                       + specs("IndexForwardingCurves", "Index"))
        fx_specs = specs("FxVolatilities", "FxVolatility")
        ir_specs = specs("SwaptionVolatilities", "SwaptionVolatility")
        if not yield_specs or not fx_specs or not ir_specs:
            raise ValueError("MinimalSetup calibration market object manifest is incomplete")
        # Native addYieldCurve de-duplicates by the last component of the spec.
        curve_ids = tuple(dict.fromkeys(spec.rsplit("/", 1)[-1] for spec in yield_specs))
        return cls(curve_ids,
                   tuple(spec.rsplit("/", 1)[-1] for spec in fx_specs),
                   ir_specs)

    def require_complete(self, *, yield_metadata: Mapping[str, object],
                         fx_vol_metadata: Mapping[str, object],
                         ir_vol_metadata: Mapping[str, object],
                         helper_cashflows: Mapping[str, object]) -> None:
        """Gate the original default report before any partial file is emitted."""
        # Delayed import avoids a module cycle: the source-bound MinimalSetup
        # report builder uses this manifest and cash-flow serializer.
        from ingot.reports.minimal_setup_calibration import SourceBoundYieldCalibration

        requested = (
            ("yield curves", set(self.yield_curve_ids), yield_metadata),
            ("FX volatility", set(self.fx_vol_ids), fx_vol_metadata),
            ("IR volatility", set(self.ir_vol_ids), ir_vol_metadata),
            ("helper cashflows", set(self.yield_curve_ids), helper_cashflows),
        )
        for label, expected, supplied in requested:
            if set(supplied) != expected or any(value is None for value in supplied.values()):
                raise ValueError(f"complete computed {label} calibration metadata is required")
        if any(not isinstance(value, VolatilityCalibrationObject) or value.market_object_id != key
               for key, value in fx_vol_metadata.items()):
            raise ValueError("computed FX volatility report objects are required")
        if any(not isinstance(value, VolatilityCalibrationObject) or value.market_object_id != key
               for key, value in ir_vol_metadata.items()):
            raise ValueError("computed IR volatility report objects are required")
        if any(not isinstance(value, SourceBoundYieldCalibration)
               or value.curve.curve_id != key for key, value in yield_metadata.items()):
            raise ValueError("source-bound computed yield curve metadata is required")
        for curve_id, rows in helper_cashflows.items():
            if not isinstance(rows, tuple):
                raise ValueError("computed helper cash-flow rows must be typed tuples")
            if not rows:
                if yield_metadata[curve_id].recipe != "direct-zero":
                    raise ValueError("empty helper cash-flow rows require a source-proven direct-zero curve")
            elif (yield_metadata[curve_id].recipe == "direct-zero"
                  or any(not isinstance(row, CalibrationCashflow)
                         or row.market_object_id != curve_id for row in rows)):
                raise ValueError("complete computed helper cash-flow rows are required")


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
        if self.market_object_type != "yieldCurve":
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


def render_calibration_cashflows(rows: tuple[CalibrationCashflow, ...], *,
                                 required_curve_ids: tuple[str, ...],
                                 direct_zero_curves: tuple[object, ...] = ()) -> str:
    """Serialize helper rows, permitting only source-bound direct-zero emptiness."""
    from ingot.reports.minimal_setup_calibration import SourceBoundYieldCalibration

    rows = tuple(rows)
    row_ids = {row.market_object_id for row in rows}
    direct_zero_curves = tuple(direct_zero_curves)
    empty_ids = {curve.curve.curve_id for curve in direct_zero_curves
                 if isinstance(curve, SourceBoundYieldCalibration)
                 and curve.recipe == "direct-zero"}
    if (not required_curve_ids or len(set(required_curve_ids)) != len(required_curve_ids)
            or len(empty_ids) != len(direct_zero_curves)
            or any(not isinstance(row, CalibrationCashflow) for row in rows)):
        raise ValueError("complete computed helper cashflows are required")
    if row_ids & empty_ids or row_ids | empty_ids != set(required_curve_ids):
        raise ValueError(
            "complete computed helper cashflows are required; empty rows need source-proven direct-zero curves")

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
