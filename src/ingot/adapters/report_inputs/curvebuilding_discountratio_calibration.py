"""Source-derived curve selection and calibration rows for DiscountRatio."""
from __future__ import annotations

from datetime import date
from math import isfinite, log
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.curvebuilding_raw_contracts import CurveBuildingRawCashflowGroup
from ingot.market_builders.rate_helper_cashflows import RateHelperCashflowGroup
from ingot.adapters.report_inputs.curvebuilding_contracts import CurveBuildingCurvesCoverage
from ingot.adapters.report_inputs.curvebuilding_discountratio_contracts import UnsupportedDiscountRatioExample
from ingot.conventions.indices import make_index
from ingot.reports.market_calibration import CalibrationHelper, YieldCalibration
from ingot.reports.market_calibration_full import (
    CalibrationCashflow,
    render_calibration_cashflows,
)


_DEFAULT_PERIODS = (
    (1, ql.Weeks), (2, ql.Weeks), (3, ql.Months), (6, ql.Months),
    (9, ql.Months), (1, ql.Years), (2, ql.Years), (3, ql.Years),
    (5, ql.Years), (7, ql.Years), (10, ql.Years), (15, ql.Years),
    (20, ql.Years), (30, ql.Years),
)


def _ql_date(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)


def _selected_curve_ids(
    coverage: CurveBuildingCurvesCoverage,
) -> tuple[tuple[str, str, str], ...]:
    result = []
    for column in coverage.columns:
        parts = column.reference.split("/")
        if (len(parts) != 3 or parts[0] != "Yield" or not column.computed
                or column.values is None):
            raise UnsupportedDiscountRatioExample("all selected curve report columns must be computed")
        result.append((column.role, column.name, parts[2]))
    curve_ids = [curve_id for _, _, curve_id in result]
    if len(set(curve_ids)) != len(curve_ids):
        raise UnsupportedDiscountRatioExample("selected curve references must have unique identities")
    return tuple(result)


def _ratio_dependencies(node: ET.Element) -> tuple[tuple[str, str], ...]:
    segment = node.find("./Segments/DiscountRatio")
    if segment is None or (segment.findtext("Type") or "").strip() != "Discount Ratio":
        raise UnsupportedDiscountRatioExample("selected GBP discount curve is not the configured DiscountRatio")
    references = []
    for tag in ("BaseCurve", "NumeratorCurve", "DenominatorCurve"):
        source = segment.find(tag)
        if source is None or not (source.text or "").strip() or not source.get("currency"):
            raise UnsupportedDiscountRatioExample(f"DiscountRatio source is missing {tag}")
        references.append((source.get("currency", "").strip().upper(), (source.text or "").strip()))
    if len({curve_id for _, curve_id in references}) != 3:
        raise UnsupportedDiscountRatioExample("DiscountRatio dependencies must identify three distinct curves")
    return tuple(references)


def _ore_quote_error(row: object) -> float:
    """Return ORE/QuantLib RateHelper::quoteError (market minus implied)."""
    implied = getattr(row, "implied_quote", None)
    if implied is not None:
        return float(row.quote) - float(implied)
    residual = float(row.residual)
    # Builders that expose only `residual` define it as implied minus market.
    # Builders with their own orientation expose `implied_quote` above.
    return -residual


def _resettable_helper_cashflows(
    groups: tuple[CurveBuildingRawCashflowGroup, ...],
    *,
    asof: date,
) -> tuple[CalibrationCashflow, ...]:
    """Bind computed local helper ledgers to the established report row type."""
    rows: list[CalibrationCashflow] = []
    for group in groups:
        fx_roles = dict(group.fx_rates_to_base)
        for flow in group.helper.cashflows:
            try:
                fx = float(fx_roles[flow.currency])
            except KeyError as exc:
                raise UnsupportedDiscountRatioExample(
                    f"helper currency {flow.currency} has no selected local-to-base FX role"
                ) from exc
            if not isfinite(fx) or fx <= 0:
                raise UnsupportedDiscountRatioExample("helper local-to-base FX rate is invalid")
            present_value = flow.amount * flow.discount_factor
            flow_type = (
                "Notional" if not flow.is_coupon else
                "InterestProjected" if flow.fixing_date is not None and flow.fixing_date > asof
                else "Interest"
            )
            rows.append(CalibrationCashflow(
                group.curve_id, group.helper.pillar_date, group.helper_type,
                group.helper.quote_key, flow.cashflow_no, flow.leg_no,
                flow.pay_date, flow_type, flow.amount, flow.currency,
                flow.coupon, flow.accrual, flow.accrual_start_date,
                flow.accrual_end_date, flow.accrued_amount, flow.fixing_date,
                flow.fixing_value, flow.notional, flow.discount_factor,
                present_value, fx, present_value * fx, group.base_currency,
            ))
    return tuple(rows)


def _rate_helper_cashflows(
    groups: tuple[RateHelperCashflowGroup, ...],
) -> tuple[CalibrationCashflow, ...]:
    """Bind already computed ordinary helper rows to the established report type."""
    rows: list[CalibrationCashflow] = []
    for group in groups:
        fx_roles = dict(group.fx_rates_to_base)
        for flow in group.cashflows:
            try:
                fx = float(fx_roles[flow.currency])
            except KeyError as exc:
                raise UnsupportedDiscountRatioExample(
                    f"helper currency {flow.currency} has no selected local-to-base FX role"
                ) from exc
            present_value = flow.amount * flow.discount_factor
            rows.append(CalibrationCashflow(
                group.curve_id, group.pillar_date, group.helper_type,
                group.quote_key, flow.cashflow_no, flow.leg_no,
                flow.pay_date, flow.flow_type, flow.amount, flow.currency,
                flow.coupon, flow.accrual, flow.accrual_start_date,
                flow.accrual_end_date, flow.accrued_amount, flow.fixing_date,
                flow.fixing_value, flow.notional, flow.discount_factor,
                present_value, fx, present_value * fx, group.base_currency,
            ))
    return tuple(rows)


def _calibration_cashflow_report(
    resettable_groups: tuple[CurveBuildingRawCashflowGroup, ...],
    rate_groups: tuple[RateHelperCashflowGroup, ...],
    *,
    asof: date,
    helper_counts: tuple[tuple[str, int], ...],
    requested: bool,
) -> tuple[tuple[CalibrationCashflow, ...], str | None, tuple[str, ...]]:
    """Render the helper CSV only when every selected source helper is captured."""
    rows = _resettable_helper_cashflows(resettable_groups, asof=asof) + _rate_helper_cashflows(rate_groups)
    expected = dict(helper_counts)
    computed = {curve_id: 0 for curve_id, _ in helper_counts}
    for group in resettable_groups + rate_groups:
        computed[group.curve_id] = computed.get(group.curve_id, 0) + 1
    if not requested:
        return rows, None, ()
    if computed == expected:
        report = render_calibration_cashflows(
            rows,
            required_curve_ids=tuple(curve_id for curve_id, _ in helper_counts),
            empty_curve_ids=tuple(curve_id for curve_id, count in helper_counts if count == 0),
        )
        return rows, report, ()
    missing = sum(max(0, expected.get(curve_id, 0) - count)
                  for curve_id, count in computed.items())
    extra = sum(max(0, count - expected.get(curve_id, 0))
                for curve_id, count in computed.items())
    reason = (
        "todaysmarketcalibration_cashflows.csv is incomplete: "
        f"computed {sum(computed.values())} RateHelper ledgers ({len(rows)} rows); "
        f"{missing} missing and {extra} unexpected helper ledgers"
    )
    return rows, None, (reason,)


def _calibrations(
    selected: tuple[tuple[str, str, str], ...],
    curves: Mapping[str, object],
    target_config: Mapping[str, ET.Element],
    shared_config: Mapping[str, ET.Element],
    helper_rows: tuple[object, ...],
    asof: date,
) -> tuple[tuple[YieldCalibration, ...], tuple[tuple[str, int], ...], float]:
    grouped: dict[str, list[object]] = {curve_id: [] for _, _, curve_id in selected}
    for row in helper_rows:
        curve_id = getattr(row, "curve_id", None) or getattr(row, "curve", None)
        if curve_id not in grouped:
            raise UnsupportedDiscountRatioExample(f"helper for unselected curve {curve_id!r}")
        grouped[curve_id].append(row)

    selected_indexes = {
        curve_id: name for role, name, curve_id in selected if role == "index"
    }
    settings = ql.Settings.instance()
    previous_date = settings.evaluationDate
    settings.evaluationDate = _ql_date(asof)
    calibrations: list[YieldCalibration] = []
    try:
        for _, _, curve_id in selected:
            curve = curves[curve_id]
            config = target_config.get(curve_id)
            if config is None:
                config = shared_config.get(curve_id)
            if config is None:
                raise UnsupportedDiscountRatioExample(f"selected curve config {curve_id} is missing")
            currency = (config.findtext("Currency") or "").strip().upper()
            helper_values = sorted(grouped[curve_id], key=lambda row: row.maturity)
            if helper_values:
                pillar_dates = tuple(sorted({row.maturity for row in helper_values}))
                if len(pillar_dates) != len(helper_values):
                    raise UnsupportedDiscountRatioExample(f"{curve_id} helper pillar dates are ambiguous")
            else:
                asof_date = _ql_date(asof)
                pillar_dates = tuple(date(
                    (asof_date + ql.Period(length, unit)).year(),
                    (asof_date + ql.Period(length, unit)).month(),
                    (asof_date + ql.Period(length, unit)).dayOfMonth(),
                ) for length, unit in _DEFAULT_PERIODS)
            helpers = tuple(CalibrationHelper(
                getattr(row, "quote_key", None) or getattr(row, "key"),
                (row.maturity,), float(row.quote), _ore_quote_error(row),
            ) for row in helper_values)
            forward_index = selected_indexes.get(curve_id)
            forward_rates = None
            if forward_index is not None:
                try:
                    index = make_index(forward_index, forwarding_curve=curve)
                except (KeyError, TypeError, ValueError, RuntimeError) as exc:
                    raise UnsupportedDiscountRatioExample(
                        f"selected index {forward_index!r} has no supported fixing convention"
                    ) from exc
                forward_rates = tuple(index.fixing(index.fixingCalendar().adjust(
                    _ql_date(pillar), ql.Preceding)) for pillar in pillar_dates)
            day_counter = curve.dayCounter()
            times = []
            zero_rates = []
            discount_factors = []
            for pillar in pillar_dates:
                qdate = _ql_date(pillar)
                df = float(curve.discount(qdate))
                year_fraction = day_counter.yearFraction(_ql_date(asof), qdate)
                if year_fraction <= 0 or df <= 0 or not isfinite(df):
                    raise UnsupportedDiscountRatioExample(f"invalid calibration point on {curve_id}/{pillar}")
                times.append(float(curve.timeFromReference(qdate)))
                zero_rates.append(-log(df) / year_fraction)
                discount_factors.append(df)
            calibrations.append(YieldCalibration(
                curve_id, currency, day_counter.name(), pillar_dates,
                tuple(times), tuple(zero_rates), tuple(discount_factors), helpers,
                forward_rates, forward_index,
            ))
    finally:
        settings.evaluationDate = previous_date

    counts = tuple(sorted((curve_id, len(rows)) for curve_id, rows in grouped.items()))
    residuals = [abs(float(row.residual)) for row in helper_rows]
    return tuple(calibrations), counts, max(residuals, default=0.0)


__all__ = [
    "_ql_date", "_selected_curve_ids", "_ratio_dependencies", "_calibrations",
    "_resettable_helper_cashflows", "_rate_helper_cashflows",
    "_calibration_cashflow_report",
]
