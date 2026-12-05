"""Source-bound deterministic ORE reports for the original Exposure FRA case.

This adapter renders only the active NPV and cashflow reports from the
independently built raw-input pricing ledger.  It also returns explicit status
for every active analytic in ``ore_fra.xml``; incomplete curves, simulation,
and XVA requests are reported as unsupported instead of being hidden or
replaced with partial output.
"""
from __future__ import annotations
import csv
import io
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
    price_original_exposure_fra,
)
from ingot.reports.ore_csv_schema import FLOW_COLUMNS, NPV_COLUMNS, NA, _csv, _maturity_time
from ingot.adapters.report_inputs.original_curves import inspect_original_curves_report
from ingot.adapters.report_inputs.exposure_fra_source import _active, _active_analytics, _fixed, _parameter, _raw_metadata, _relative_output
from ingot.adapters.report_inputs.exposure_fra_types import COMPLETE, ExposureFraAnalyticStatus, ExposureFraReportBundle, ExposureFraReportError, INACTIVE, UNSUPPORTED

def _npv_csv(source: ExposureFraPricingDiagnostic, analytics: dict[str, ET.Element],
             metadata: dict[str, dict[str, object]]) -> tuple[str, int]:
    request = analytics.get("npv")
    if request is None or not _active(request):
        raise ExposureFraReportError("the original FRA NPV analytic must be active")
    if _parameter(request, "baseCurrency", "EUR") != "EUR":
        raise ExposureFraReportError("only the original EUR NPV report basis is supported")
    asof = source.market.asof
    role = source.market.roles["pricing"]
    rows = []
    for trade_id in sorted(metadata):
        item = metadata[trade_id]
        local_currency = str(item["currency"])
        fx_to_base = 1.0 if local_currency == "EUR" else role.local_to_eur(local_currency)
        local_npv = sum(row.amount_local * row.discount_factor for row in source.cashflows
                        if row.trade_id == trade_id)
        base_npv = local_npv * fx_to_base
        source_npv = source.npv_eur[trade_id]
        if abs(base_npv - source_npv) > 1e-7:
            raise ExposureFraReportError(f"{trade_id} local/base NPV does not reconcile to its source ledger")
        notional = float(item["notional"])
        notional_base = notional * fx_to_base
        maturity = item["maturity"]
        assert isinstance(maturity, date)
        rows.append({
            "#TradeId": trade_id,
            "TradeType": item["trade_type"],
            "Maturity": maturity.isoformat(),
            "MaturityTime": _fixed(_maturity_time(asof, maturity), 6, "maturity time"),
            "NPV": _fixed(local_npv, 6, "local NPV"),
            "NpvCurrency": local_currency,
            "NPV(Base)": _fixed(base_npv, 6, "base NPV"),
            "BaseCurrency": "EUR",
            "Notional": _fixed(notional, 2, "notional"),
            "NotionalCurrency": local_currency,
            "Notional(Base)": _fixed(notional_base, 2, "base notional"),
            "NettingSet": item["netting_set"],
            "CounterParty": item["counterparty"],
        })
    return _csv(NPV_COLUMNS, rows), len(rows)

def _accrual_fraction(row: ExposureFraCashflow, leg_kind: str) -> float:
    start, end = ql.Date.from_date(row.accrual_start), ql.Date.from_date(row.accrual_end)
    if leg_kind == "Fixed":
        return float(ql.Thirty360(ql.Thirty360.USA).yearFraction(start, end))
    return float(ql.Actual360().yearFraction(start, end))

def _cashflow_csv(source: ExposureFraPricingDiagnostic, analytics: dict[str, ET.Element],
                  metadata: dict[str, dict[str, object]]) -> tuple[str, int]:
    request = analytics.get("cashflow")
    if request is None or not _active(request):
        raise ExposureFraReportError("the original FRA cashflow analytic must be active")
    include_past = _parameter(request, "includePastCashflows", "N")
    if include_past != "N":
        raise ExposureFraReportError("cashflow report requires includePastCashflows=N")

    roles = source.market.roles["pricing"]
    asof = source.market.asof
    report_rows: list[dict[str, object]] = []
    counters: dict[tuple[str, int], int] = {}
    for row in source.cashflows:
        item = metadata[row.trade_id]
        if row.leg_number >= int(item["leg_count"]):
            raise ExposureFraReportError(f"{row.trade_id} cashflow references an unknown leg")
        kind = item["leg_kind"][row.leg_number]
        if asof > row.accrual_start:
            raise ExposureFraReportError("source FRA report would require nonzero accrued cashflows")
        accrual = _accrual_fraction(row, kind)
        notional = float(item["notional"])
        leg_rate = float(item["leg_rates"][row.leg_number])
        spread = float(item["leg_spreads"][row.leg_number])
        if row.trade_id == "fra1":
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
        base_npv = local_npv * row.fx_local_to_eur
        if abs(base_npv - row.present_value_eur) > 1e-7:
            raise ExposureFraReportError("cashflow local/base present value does not reconcile")
        projected = row.fixing_date is not None and row.fixing_date > asof
        report_rows.append({
            "#TradeId": row.trade_id,
            "Type": item["trade_type"],
            "CashflowNo": counters[key],
            "LegNo": row.leg_number,
            "PayDate": row.payment_date.isoformat(),
            "FlowType": "InterestProjected" if projected else "Interest",
            "Amount": _fixed(row.amount_local, 4, "cashflow amount"),
            "Currency": row.currency,
            "Coupon": _fixed(coupon, 10, "coupon"),
            "Accrual": _fixed(accrual, 10, "accrual"),
            "AccrualStartDate": row.accrual_start.isoformat(),
            "AccrualEndDate": row.accrual_end.isoformat(),
            "AccruedAmount": _fixed(0.0, 4, "accrued amount"),
            "fixingDate": row.fixing_date.isoformat() if row.fixing_date else NA,
            "fixingValue": _fixed(fixing_value, 10, "fixing value") if fixing_value is not None else NA,
            "Notional": _fixed(notional, 4, "cashflow notional"),
            "DiscountFactor": _fixed(row.discount_factor, 10, "discount factor"),
            "PresentValue": _fixed(local_npv, 10, "cashflow PV"),
            "FXRate(Local-Base)": _fixed(row.fx_local_to_eur, 10, "cashflow FX"),
            "PresentValue(Base)": _fixed(base_npv, 10, "cashflow base PV"),
            "BaseCurrency": "EUR",
            "FloorStrike": NA,
            "CapStrike": NA,
            "FloorVolatility": NA,
            "CapVolatility": NA,
            "EffectiveFloorVolatility": NA,
            "EffectiveCapVolatility": NA,
        })
    report_rows.sort(key=lambda item: (str(item["#TradeId"]), int(item["LegNo"]), int(item["CashflowNo"])))
    return _csv(FLOW_COLUMNS, report_rows), len(report_rows)

def render_original_exposure_fra_reports(ore_xml: Path) -> ExposureFraReportBundle:
    """Price raw source inputs and render supported deterministic ORE reports.

    No ORE output is read here. The complete active analytic request is carried
    beside the generated reports, including explicit blockers for unsupported
    curves, simulation, and XVA work.
    """
    source = price_original_exposure_fra(Path(ore_xml))
    if source.curve_kind != "ordinary_pricing" or source.simulation_market is not None:
        raise ExposureFraReportError("ordinary pricing basis required for deterministic reports")
    entrypoint = source.market.entrypoint
    raw = entrypoint.read_bytes()
    root = ET.fromstring(raw)
    analytics = _active_analytics(root)
    metadata = _raw_metadata(root, source)
    if set(metadata) != {"fra1", "averageOIS", "averageOIS1", "averageOIS2"}:
        raise ExposureFraReportError("the original FRA trade set changed")

    reports: dict[str, str] = {}
    statuses: list[ExposureFraAnalyticStatus] = []
    for name in ("npv", "cashflow"):
        analytic = analytics.get(name)
        if analytic is None or not _active(analytic):
            raise ExposureFraReportError(f"the original {name} analytic must be active")
        if name == "npv":
            content, row_count = _npv_csv(source, analytics, metadata)
            default_file = "npv.csv"
        else:
            content, row_count = _cashflow_csv(source, analytics, metadata)
            default_file = "flows.csv"
        output_file = _relative_output(analytic, default_file)
        if output_file in reports:
            raise ExposureFraReportError("active FRA reports target the same output file")
        reports[output_file] = content
        statuses.append(ExposureFraAnalyticStatus(name, True, COMPLETE, output_file, row_count))

    curves = analytics.get("curves")
    if curves is not None and _active(curves):
        coverage = inspect_original_curves_report(entrypoint)
        missing = tuple(column.name for column in coverage.columns if not column.computed)
        blockers = tuple(f"curve object {name} is not built from the pinned Exposure market" for name in missing)
        if coverage.market_calibration_blocker:
            blockers += (coverage.market_calibration_blocker,)
        if not blockers:
            blockers = ("the requested curves analytic is not fully verified",)
        statuses.append(ExposureFraAnalyticStatus(
            "curves", True, UNSUPPORTED, _relative_output(curves, "curves.csv"), None, blockers))
    elif curves is not None:
        statuses.append(ExposureFraAnalyticStatus("curves", False, INACTIVE, None, None))

    for name in ("simulation", "xva"):
        analytic = analytics.get(name)
        if analytic is None or not _active(analytic):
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
        statuses.append(ExposureFraAnalyticStatus(
            name, _active(analytic), INACTIVE if not _active(analytic) else UNSUPPORTED,
            None, None, () if not _active(analytic) else ("no source-bound report adapter is available",)))

    return ExposureFraReportBundle(
        sha256(raw).hexdigest(), source.market.source_sha256, source.valuation_digest,
        reports, tuple(statuses))
