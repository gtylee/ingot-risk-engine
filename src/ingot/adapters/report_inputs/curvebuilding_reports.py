"""Assemble explicitly scoped reports from raw CurveBuilding valuations.

This adapter publishes only rows backed by computed portfolio and curve values.
It records every requested but unavailable source row or auxiliary report.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from math import isclose
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

from ingot.adapters.report_inputs.curvebuilding_contracts import (
    CurveBuildingCurvesCoverage,
)
from ingot.adapters.report_inputs.curvebuilding_portfolio_types import (
    DEFERRED_SWAP,
    DUPLICATE_ID,
    UNSUPPORTED_PRODUCT,
    CurveBuildingPortfolioError,
    CurveBuildingPortfolioResult,
)
from ingot.cashflows.ore_swap import DatedSwapCouponValue
from ingot.reports.curves import CurveReportColumn, CurveReportValues, render_curves_csv
from ingot.reports.market_calibration import MARKET_CALIBRATION_FILENAME
from ingot.reports.market_calibration_full import MARKET_CALIBRATION_CASHFLOWS_FILENAME
from ingot.reports.ore_cashflow import (
    OreCashflowNumberFormat,
    OreCashflowReportRow,
    render_ore_cashflow_report,
)


@dataclass(frozen=True, slots=True)
class CurveBuildingScopedReports:
    """In-memory reports for computed source trades and curves only."""

    case_id: str
    source_sha256: tuple[tuple[str, str], ...]
    requested_files: tuple[str, ...]
    reports: Mapping[str, str]
    data_rows: Mapping[str, int]
    unavailable_reports: Mapping[str, str]
    deferred_trade_ids: tuple[str, ...]
    duplicate_trade_row_ids: tuple[str, ...]
    unsupported_curve_columns: tuple[str, ...]
    diagnostic_reports: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        hashes = tuple(self.source_sha256)
        requested = tuple(self.requested_files)
        reports = dict(self.reports)
        counts = dict(self.data_rows)
        unavailable = dict(self.unavailable_reports)
        diagnostics = dict(self.diagnostic_reports)
        if (not self.case_id or not hashes
                or len({name for name, _ in hashes}) != len(hashes)
                or any(not name or len(value) != 64
                       or any(char not in "0123456789abcdef" for char in value)
                       for name, value in hashes)
                or not requested or len(set(requested)) != len(requested)
                or set(reports) & set(unavailable)
                or set(reports) | set(unavailable) != set(requested)
                or set(counts) != set(reports)
                or set(diagnostics) & set(requested)
                or any(Path(name).name != name or not content.endswith("\n")
                       for name, content in diagnostics.items())
                or any(not name or Path(name).name != name for name in requested)
                or any(not isinstance(content, str) or not content.endswith("\n")
                       for content in reports.values())
                or any(isinstance(count, bool) or not isinstance(count, int) or count < 0
                       for count in counts.values())
                or any(not reason for reason in unavailable.values())
                or len(set(self.deferred_trade_ids)) != len(self.deferred_trade_ids)
                or len(set(self.unsupported_curve_columns)) != len(self.unsupported_curve_columns)):
            raise ValueError("CurveBuilding scoped report manifest is incomplete")
        object.__setattr__(self, "source_sha256", hashes)
        object.__setattr__(self, "requested_files", requested)
        object.__setattr__(self, "reports", MappingProxyType(reports))
        object.__setattr__(self, "data_rows", MappingProxyType(counts))
        object.__setattr__(self, "unavailable_reports", MappingProxyType(unavailable))
        object.__setattr__(self, "diagnostic_reports", MappingProxyType(diagnostics))
        object.__setattr__(self, "deferred_trade_ids", tuple(self.deferred_trade_ids))
        object.__setattr__(self, "duplicate_trade_row_ids", tuple(self.duplicate_trade_row_ids))
        object.__setattr__(self, "unsupported_curve_columns", tuple(self.unsupported_curve_columns))

    @property
    def complete_for_raw_request(self) -> bool:
        return (not self.unavailable_reports and not self.deferred_trade_ids
                and not self.duplicate_trade_row_ids and not self.unsupported_curve_columns)


def _cashflow_row(
    value: DatedSwapCouponValue,
    *,
    trade_type: str,
    cashflow_no: int,
    leg_no: int,
    fx_rate: float,
    base_currency: str,
) -> OreCashflowReportRow | None:
    if value.settled:
        return None
    discount = value.discount_factor
    if discount is None or discount <= 0:
        raise CurveBuildingPortfolioError("unsettled cashflow needs a computed discount factor")
    present_value_base = value.signed_npv * fx_rate
    if value.flow_type == "Notional":
        fields = {
            "coupon": None,
            "accrual": None,
            "accrual_start": None,
            "accrual_end": None,
            "accrued_amount": None,
            "fixing_date": None,
            "fixing_value": None,
            "notional": None,
        }
    else:
        if value.flow_type not in {"Interest", "InterestProjected"} or value.accrual_fraction <= 0:
            raise CurveBuildingPortfolioError(
                f"unsupported source cashflow type {value.flow_type!r}"
            )
        fields = {
            "coupon": value.coupon_rate,
            "accrual": value.accrual_fraction,
            "accrual_start": value.accrual_start,
            "accrual_end": value.accrual_end,
            "accrued_amount": value.signed_accrued_amount,
            "fixing_date": value.fixing_date,
            "fixing_value": value.fixing_value,
            "notional": value.notional,
        }
    return OreCashflowReportRow(
        trade_id=value.trade_id,
        trade_type=trade_type,
        cashflow_no=cashflow_no,
        leg_no=leg_no,
        payment_date=value.payment_date,
        flow_type=value.flow_type,
        amount=value.signed_amount,
        currency=value.currency,
        coupon=fields["coupon"],
        accrual=fields["accrual"],
        accrual_start=fields["accrual_start"],
        accrual_end=fields["accrual_end"],
        accrued_amount=fields["accrued_amount"],
        fixing_date=fields["fixing_date"],
        fixing_value=fields["fixing_value"],
        notional=fields["notional"],
        discount_factor=discount,
        present_value=value.signed_npv,
        fx_rate_local_to_base=fx_rate,
        present_value_base=present_value_base,
        base_currency=base_currency,
    )


def _fra_cashflow_row(value, *, asof, base_currency: str) -> OreCashflowReportRow:
    if value.accrual_start <= asof:
        raise CurveBuildingPortfolioError(
            "FRA cashflow reporting with accrued in-progress contracts is unsupported"
        )
    coupon_rate = value.fixing_value - value.strike
    present_value = value.signed_settlement_amount * value.discount_factor
    if not isclose(present_value, value.report_row.npv_local, rel_tol=0.0, abs_tol=1e-8):
        raise CurveBuildingPortfolioError("FRA settlement cashflow differs from its computed NPV")
    return OreCashflowReportRow(
        trade_id=value.trade_id,
        trade_type=value.report_row.trade_type,
        cashflow_no=1,
        leg_no=0,
        payment_date=value.accrual_end,
        flow_type="InterestProjected" if value.fixing_date > asof else "Interest",
        amount=value.signed_settlement_amount,
        currency=value.report_row.npv_currency,
        coupon=coupon_rate,
        accrual=value.accrual_fraction,
        accrual_start=value.accrual_start,
        accrual_end=value.accrual_end,
        accrued_amount=0.0,
        fixing_date=value.fixing_date,
        fixing_value=value.fixing_value,
        notional=value.report_row.notional,
        discount_factor=value.discount_factor,
        present_value=present_value,
        fx_rate_local_to_base=value.fx_rate_local_to_base,
        present_value_base=present_value * value.fx_rate_local_to_base,
        base_currency=base_currency,
    )


def _cashflow_report_rows(portfolio: CurveBuildingPortfolioResult) -> tuple[OreCashflowReportRow, ...]:
    rows: list[OreCashflowReportRow] = []
    for valuation in sorted(portfolio.swap_valuations, key=lambda value: value.trade_id):
        values = valuation.coupons
        local_pv = sum(value.signed_npv for value in values)
        if not isclose(local_pv, valuation.report_row.npv_local, rel_tol=0.0, abs_tol=1e-8):
            raise CurveBuildingPortfolioError(
                f"computed Swap cashflows do not sum to the NPV for {valuation.trade_id}"
            )
        source_legs = sorted({value.leg_number for value in values
                              if value.flow_type != "Notional"})
        if len(source_legs) != 2:
            raise CurveBuildingPortfolioError("source swap cashflow report needs two coupon legs")
        principal_legs = sorted({value.leg_number for value in values
                                 if value.flow_type == "Notional"})
        native_principal_leg = {
            source_leg: len(source_legs) + offset
            for offset, source_leg in enumerate(principal_legs)
        }
        principal_rows = {
            leg: sorted(
                (value for value in values
                 if value.leg_number == leg and value.flow_type == "Notional"),
                key=lambda value: (value.payment_date, value.coupon_number),
            )
            for leg in principal_legs
        }
        principal_number = {
            (leg, value.coupon_number): number
            for leg, leg_values in principal_rows.items()
            for number, value in enumerate(leg_values, 1)
        }
        for value in values:
            if value.flow_type == "Notional":
                leg_no = native_principal_leg[value.leg_number]
                number = principal_number[value.leg_number, value.coupon_number]
            else:
                leg_no = value.leg_number - 1
                number = value.coupon_number
            row = _cashflow_row(
                value,
                trade_type="Swap",
                cashflow_no=number,
                leg_no=leg_no,
                fx_rate=valuation.fx_rate_local_to_base,
                base_currency=portfolio.base_currency,
            )
            if row is not None:
                rows.append(row)
    for valuation in sorted(portfolio.fra_valuations, key=lambda value: value.trade_id):
        rows.append(_fra_cashflow_row(
            valuation, asof=portfolio.asof, base_currency=portfolio.base_currency,
        ))
    rows.sort(key=lambda row: (row.trade_id, row.leg_no, row.cashflow_no))
    return tuple(rows)


def _cashflow_include_past(source_xml: bytes) -> bool:
    try:
        root = ET.fromstring(source_xml)
    except ET.ParseError as exc:
        raise CurveBuildingPortfolioError("source ORE XML is invalid for cashflow options") from exc
    nodes = root.findall("./Analytics/Analytic[@type='cashflow']")
    if len(nodes) != 1:
        raise CurveBuildingPortfolioError("one active source cashflow analytic is required")
    parameters: dict[str, str] = {}
    for node in nodes[0].findall("./Parameter"):
        name = (node.get("name") or "").strip()
        if not name or name in parameters:
            raise CurveBuildingPortfolioError("cashflow analytic parameters are ambiguous")
        parameters[name] = (node.text or "").strip()
    token = parameters.get("includePastCashflows", "N").upper()
    if token in {"N", "NO", "FALSE", "0"}:
        return False
    if token in {"Y", "YES", "TRUE", "1"}:
        return True
    raise CurveBuildingPortfolioError("cashflow includePastCashflows must be boolean")


def build_curvebuilding_scoped_reports(
    portfolio: CurveBuildingPortfolioResult,
    curves: CurveBuildingCurvesCoverage,
) -> CurveBuildingScopedReports:
    """Render available report rows and retain missing source outputs as blockers.

    NPV, cashflow, and curves CSVs contain only computed rows. The result keeps
    missing trade IDs, curve columns, and today's-market calibration outputs
    alongside the partial files so callers cannot mistake them for a complete
    execution of the original analytics request.
    """
    if not isinstance(portfolio, CurveBuildingPortfolioResult):
        raise TypeError("source-computed CurveBuilding portfolio values are required")
    if not isinstance(curves, CurveBuildingCurvesCoverage):
        raise TypeError("source-computed CurveBuilding curve coverage is required")
    entrypoint = portfolio.source_entrypoint
    if entrypoint.is_symlink() or not entrypoint.is_file():
        raise CurveBuildingPortfolioError("source ORE entrypoint must remain a regular file")
    source_xml = entrypoint.read_bytes()
    digest = sha256(source_xml).hexdigest()
    curve_hashes = dict(curves.source_hashes)
    if (portfolio.source_sha256.get("ore.xml") != digest
            or curve_hashes.get("ore.xml") != digest
            or portfolio.asof != curves.asof
            or curves.case_id != f"{entrypoint.parent.parent.name}/{entrypoint.name}"):
        raise CurveBuildingPortfolioError("portfolio and curves report inputs have different provenance")
    shared_names = set(portfolio.source_sha256).intersection(curve_hashes)
    for name in shared_names:
        if portfolio.source_sha256[name] != curve_hashes[name]:
            raise CurveBuildingPortfolioError(
                f"portfolio and curves report source digests differ for {name}"
            )
    if _cashflow_include_past(source_xml):
        raise CurveBuildingPortfolioError(
            "includePastCashflows=Y is not supported by this scoped report adapter"
        )
    if "npv" not in portfolio.active_output_files or "cashflow" not in portfolio.active_output_files:
        raise CurveBuildingPortfolioError("source NPV and cashflow analytics must both be active")
    if ("curves" not in portfolio.active_output_files
            or portfolio.active_output_files["curves"] != curves.request.output_file_name):
        raise CurveBuildingPortfolioError("active source curves report differs from typed curves request")

    reports: dict[str, str] = {}
    row_counts: dict[str, int] = {}
    unavailable: dict[str, str] = {}
    requested = []
    npv_name = portfolio.active_output_files["npv"]
    reports[npv_name] = portfolio.npv_excerpt
    row_counts[npv_name] = max(0, len(portfolio.npv_excerpt.splitlines()) - 1)
    requested.append(npv_name)

    cashflow_name = portfolio.active_output_files["cashflow"]
    cashflow_rows = _cashflow_report_rows(portfolio)
    reports[cashflow_name] = render_ore_cashflow_report(
        cashflow_rows, number_format=OreCashflowNumberFormat.SOURCE_FIXED,
    )
    row_counts[cashflow_name] = len(cashflow_rows)
    requested.append(cashflow_name)

    curves_name = curves.request.output_file_name
    computed_columns = tuple(column for column in curves.columns if column.computed)
    if computed_columns:
        values = CurveReportValues(
            curves.grid,
            tuple(CurveReportColumn(column.name, column.values) for column in computed_columns),
        )
        reports[curves_name] = render_curves_csv(values)
        row_counts[curves_name] = len(curves.grid)
    else:
        unavailable[curves_name] = "no selected curve columns have computed source values"
    requested.append(curves_name)

    diagnostics = {}
    if curves.request.output_todays_market_calibration:
        from ingot.adapters.report_inputs.source_calibration_reports import (
            build_requested_source_calibration_reports,
        )
        calibration_error = ""
        try:
            calibration = build_requested_source_calibration_reports(entrypoint)
        except (ValueError, RuntimeError, ArithmeticError, OSError, KeyError) as exc:
            calibration, calibration_error = None, str(exc)
        if calibration is not None:
            diagnostics.update(calibration.files)
        reason = curves.market_calibration_blocker or (
            "the raw request enables today's-market calibration, but this adapter has no "
            "complete selected curve calibrationInfo manifest"
        )
        if calibration_error:
            reason += ": " + calibration_error
        elif calibration is not None and not calibration.complete:
            reason = ("native companion includes market objects outside the scoped rates "
                      "calibration; see todaysmarketcalibration_coverage.json")
        for name in (MARKET_CALIBRATION_FILENAME, MARKET_CALIBRATION_CASHFLOWS_FILENAME):
            requested.append(name)
            if name in diagnostics:
                reports[name] = diagnostics.pop(name)
                row_counts[name] = len(reports[name].splitlines()) - 1
            else:
                unavailable[name] = reason

    supported_analytics = {"npv", "cashflow", "curves"}
    for analytic in set(portfolio.active_analytics) - supported_analytics:
        name = portfolio.active_output_files[analytic]
        unavailable[name] = f"active {analytic} analytic is outside this scoped report adapter"
        requested.append(name)

    statuses = portfolio.trade_statuses
    deferred = tuple(sorted({row.trade_id for row in statuses
                             if row.status in {DEFERRED_SWAP, UNSUPPORTED_PRODUCT}}))
    duplicates = tuple(row.trade_id for row in statuses if row.status == DUPLICATE_ID)
    unsupported_columns = tuple(column.name for column in curves.blocked_columns)
    sources = tuple(sorted(
        [(f"portfolio/{name}", value) for name, value in portfolio.source_sha256.items()]
        + [(f"curves/{name}", value) for name, value in curves.source_hashes]
    ))
    return CurveBuildingScopedReports(
        case_id=curves.case_id,
        source_sha256=sources,
        requested_files=tuple(requested),
        reports=reports,
        data_rows=row_counts,
        unavailable_reports=unavailable,
        deferred_trade_ids=deferred,
        duplicate_trade_row_ids=duplicates,
        unsupported_curve_columns=unsupported_columns,
        diagnostic_reports=diagnostics,
    )


__all__ = ["CurveBuildingScopedReports", "build_curvebuilding_scoped_reports"]
