"""Source-bound deterministic ORE reports for FRA and overnight portfolios.

This adapter renders active NPV and cashflow reports from the raw pricing
ledger and independently complete curve reports from the source market.
Incomplete curves, simulation and XVA requests remain explicit.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET
import QuantLib as ql
from ingot.adapters.scenario_inputs.exposure_fra_diagnostic import (
    ExposureFraCashflow,
    ExposureFraPricingDiagnostic,
    price_exposure_fra_overnight_portfolio,
)
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.adapters.report_inputs.exposure_ordinary_rows import ExposureOrdinaryRows
from ingot.reports.curves import render_curves_csv
from ingot.reports.ore_cashflow import (
    OreCashflowNumberFormat, OreCashflowReportRow, render_ore_cashflow_report,
)
from ingot.reports.ore_npv import OreNpvNumberFormat, OreNpvReportRow, render_ore_npv_report
from ingot.reports.ore_request import OreAnalyticRequest, OreReportRequestError, parse_ore_boolean
from ingot.reports.ore_csv_schema import _maturity_time
from ingot.adapters.report_inputs.original_curves import inspect_original_curves_report
from ingot.adapters.report_inputs.exposure_fra_source import _raw_metadata
from ingot.adapters.report_inputs.exposure_fra_types import COMPLETE, ExposureFraAnalyticStatus, ExposureFraReportBundle, ExposureFraReportError, INACTIVE, UNSUPPORTED

def _npv_rows(source: ExposureFraPricingDiagnostic, metadata, base_currency):
    asof = source.market.asof
    role = source.market.roles["pricing"]
    rows: list[OreNpvReportRow] = []
    for trade_id in sorted(metadata):
        item = metadata[trade_id]
        local_currency = str(item["currency"])
        fx_to_base = role.local_to(local_currency,base_currency)
        local_npv = sum(row.amount_local * row.discount_factor for row in source.cashflows
                        if row.trade_id == trade_id)
        base_npv = local_npv * fx_to_base
        source_npv = source.npv_base[trade_id]
        if abs(base_npv - source_npv) > 1e-7:
            raise ExposureFraReportError(f"{trade_id} local/base NPV does not reconcile to its source ledger")
        notional = float(item["notional"])
        notional_base = notional * fx_to_base
        maturity = item["maturity"]
        assert isinstance(maturity, date)
        rows.append(OreNpvReportRow(
            trade_id=trade_id, trade_type=str(item["trade_type"]), maturity=maturity,
            maturity_time=_maturity_time(asof, maturity), npv_local=local_npv,
            npv_currency=local_currency, npv_base=base_npv, base_currency=base_currency,
            notional=notional, notional_currency=local_currency,
            notional_base=notional_base, netting_set=str(item["netting_set"]),
            counterparty=str(item["counterparty"]),
        ))
    return tuple(rows)


def _npv_csv(source, analytics, metadata, base_currency):
    request=analytics.get("npv")
    if request is None or not request.active:
        raise ExposureFraReportError("the original FRA NPV analytic must be active")
    rows=_npv_rows(source,metadata,base_currency)
    return render_ore_npv_report(rows,number_format=OreNpvNumberFormat.SOURCE_FIXED),len(rows)

def _cashflow_rows(source: ExposureFraPricingDiagnostic, metadata, base_currency):
    roles = source.market.roles["pricing"]
    asof = source.market.asof
    report_rows: list[OreCashflowReportRow] = []
    counters: dict[tuple[str, int], int] = {}
    for row in source.cashflows:
        item = metadata[row.trade_id]
        if row.leg_number >= int(item["leg_count"]):
            raise ExposureFraReportError(f"{row.trade_id} cashflow references an unknown leg")
        kind = item["leg_kind"][row.leg_number]
        if asof > row.accrual_start:
            raise ExposureFraReportError("source FRA report would require nonzero accrued cashflows")
        accrual = row.accrual_fraction
        notional = float(item["notional"])
        leg_rate = float(item["leg_rates"][row.leg_number])
        spread = float(item["leg_spreads"][row.leg_number])
        if kind == "fra":
            if row.projected_rate is None:
                raise ExposureFraReportError("source FRA fixing was not computed")
            coupon = row.projected_rate - leg_rate
            fixing_value = row.projected_rate
        elif kind == "Fixed":
            coupon = leg_rate
            fixing_value = None
        else:
            if row.projected_rate is None:
                raise ExposureFraReportError(f"{row.trade_id} floating coupon fixing was not computed")
            coupon = row.projected_rate
            fixing_value = coupon - spread
        key = (row.trade_id, row.leg_number)
        counters[key] = counters.get(key, 0) + 1
        local_npv = row.amount_local * row.discount_factor
        base_npv = local_npv * row.fx_local_to_base
        if abs(base_npv - row.present_value_base) > 1e-7:
            raise ExposureFraReportError("cashflow local/base present value does not reconcile")
        report_fixing = row.fixing_date
        if kind == "Floating":
            # Native overnight coupon fixingDate() publishes the final daily
            # fixing, not the first accrued observation. Source pricing still
            # retains the full daily sequence and first fixing internally.
            from ingot.conventions.indices import make_index
            index = make_index(item["leg_indices"][row.leg_number])
            calendar = index.fixingCalendar()
            end = ql.Date.from_date(row.accrual_end)
            last_value = calendar.advance(end, -1, ql.Days, ql.Preceding)
            fixing = calendar.advance(last_value, -item["fixing_lags"][row.leg_number],
                                      ql.Days, ql.Preceding)
            report_fixing = date(fixing.year(), fixing.month(), fixing.dayOfMonth())
        projected = report_fixing is not None and report_fixing > asof
        report_rows.append(OreCashflowReportRow(
            trade_id=row.trade_id, trade_type=str(item["trade_type"]),
            cashflow_no=counters[key], leg_no=row.leg_number,
            payment_date=row.payment_date,
            flow_type="InterestProjected" if projected else "Interest",
            amount=row.amount_local, currency=row.currency, coupon=coupon,
            accrual=accrual, accrual_start=row.accrual_start,
            accrual_end=row.accrual_end, accrued_amount=0.0,
            fixing_date=report_fixing, fixing_value=fixing_value,
            notional=notional, discount_factor=row.discount_factor,
            present_value=local_npv, fx_rate_local_to_base=row.fx_local_to_base,
            present_value_base=base_npv, base_currency=base_currency,
        ))
    report_rows.sort(key=lambda item: (item.trade_id, item.leg_no, item.cashflow_no))
    return tuple(report_rows)


def _cashflow_csv(source, analytics, metadata, base_currency):
    request=analytics.get("cashflow")
    if request is None or not request.active:
        raise ExposureFraReportError("the original FRA cashflow analytic must be active")
    try:
        include_past = parse_ore_boolean(request.parameter("includePastCashflows") or "N",
                                         "cashflow/includePastCashflows")
    except OreReportRequestError as exc:
        raise ExposureFraReportError(str(exc)) from exc
    if include_past:
        raise ExposureFraReportError("cashflow report requires includePastCashflows=N")
    rows=_cashflow_rows(source,metadata,base_currency)
    return render_ore_cashflow_report(rows,number_format=OreCashflowNumberFormat.SOURCE_FIXED),len(rows)


def price_exposure_fra_overnight_ordinary_rows(source: ExposureFraPricingDiagnostic) -> ExposureOrdinaryRows:
    """Contribute the selected source ledger's complete typed report rows."""
    if source.curve_kind!="ordinary_pricing" or source.simulation_market is not None:
        raise ExposureFraReportError("ordinary FRA pricing basis required for report rows")
    metadata=_raw_metadata(source)
    base=source.market.report_request.base_currency
    return ExposureOrdinaryRows(_npv_rows(source,metadata,base),_cashflow_rows(source,metadata,base))

def render_original_exposure_fra_reports(ore_xml: Path) -> ExposureFraReportBundle:
    """Price raw source inputs and render supported deterministic ORE reports.

    No ORE output is read here. The complete active analytic request is carried
    beside the generated reports, including explicit blockers for unsupported
    curves, simulation, and XVA work.
    """
    entrypoint = Path(ore_xml).resolve()
    try:
        raw = entrypoint.read_bytes()
        root = ET.fromstring(raw)
    except (OSError, ET.ParseError) as exc:
        raise ExposureFraReportError("cannot read original FRA ORE report request") from exc
    try:
        report_request = read_ore_report_request(root)
        for item in report_request.analytics:
            _ = item.active
    except OreReportRequestError as exc:
        raise ExposureFraReportError(str(exc)) from exc
    base_currency = report_request.base_currency

    source = price_exposure_fra_overnight_portfolio(entrypoint)
    if source.curve_kind != "ordinary_pricing" or source.simulation_market is not None:
        raise ExposureFraReportError("ordinary pricing basis required for deterministic reports")
    if source.market.entrypoint != entrypoint:
        raise ExposureFraReportError("priced FRA market belongs to a different source entrypoint")
    analytics = report_request.by_name
    metadata = _raw_metadata(source)

    reports: dict[str, str] = {}
    statuses: list[ExposureFraAnalyticStatus] = []
    for name in ("npv", "cashflow"):
        analytic = analytics.get(name)
        if analytic is None:
            continue
        if not analytic.active:
            statuses.append(ExposureFraAnalyticStatus(name,False,INACTIVE,None,None))
            continue
        if name == "npv":
            content, row_count = _npv_csv(source, analytics, metadata, base_currency)
            default_file = "npv.csv"
        else:
            content, row_count = _cashflow_csv(source, analytics, metadata, base_currency)
            default_file = "flows.csv"
        try:
            output_file = analytic.output_file(default_file)
        except OreReportRequestError as exc:
            raise ExposureFraReportError(str(exc)) from exc
        if output_file in reports:
            raise ExposureFraReportError("active FRA reports target the same output file")
        reports[output_file] = content
        statuses.append(ExposureFraAnalyticStatus(name, True, COMPLETE, output_file, row_count))

    coverage = None
    curves = analytics.get("curves")
    if curves is not None and curves.active:
        coverage = inspect_original_curves_report(source.market)
        blockers = tuple(
            f"{column.role} {column.name} ({column.reference}): {column.blocker}"
            for column in coverage.blocked_columns)
        try:
            output_file = curves.output_file("curves.csv")
        except OreReportRequestError as exc:
            raise ExposureFraReportError(str(exc)) from exc
        if coverage.complete_curves_csv_available:
            if output_file in reports:
                raise ExposureFraReportError("active FRA reports target the same output file")
            reports[output_file] = render_curves_csv(coverage.report_values)
            statuses.append(ExposureFraAnalyticStatus(
                "curves", True, COMPLETE, output_file, len(coverage.grid)))
        else:
            statuses.append(ExposureFraAnalyticStatus(
                "curves", True, UNSUPPORTED, output_file, None, blockers))
    elif curves is not None:
        statuses.append(ExposureFraAnalyticStatus("curves", False, INACTIVE, None, None))

    for name in ("simulation", "xva"):
        analytic = analytics.get(name)
        if analytic is None or not analytic.active:
            if analytic is not None:
                statuses.append(ExposureFraAnalyticStatus(name, False, INACTIVE, None, None))
            continue
        prefix = f"{name}:"
        blockers = tuple(value for value in source.unfulfilled_analytics if value.startswith(prefix))
        if not blockers:
            blockers = (f"{name} analytic is active but has no complete source-bound implementation",)
        statuses.append(ExposureFraAnalyticStatus(name, True, UNSUPPORTED, None, None, blockers))

    for name, analytic in analytics.items():
        if name in {"npv", "cashflow", "curves", "simulation", "xva"}:
            continue
        active = analytic.active
        statuses.append(ExposureFraAnalyticStatus(
            name, active, INACTIVE if not active else UNSUPPORTED,
            None, None, () if not active else ("no source-bound report adapter is available",)))

    source.market.assert_sources_unchanged()
    return ExposureFraReportBundle(
        sha256(raw).hexdigest(), source.market.source_sha256, source.valuation_digest,
        reports, tuple(statuses), coverage)
