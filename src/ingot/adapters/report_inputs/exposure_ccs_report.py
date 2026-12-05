"""Computed ORE-format reports for the original Exposure CCS portfolio.

The adapter first prices the unchanged source portfolio through the bounded
Exposure market path. It then maps those valued coupons and principal events
to ORE's deterministic additional-results and cashflow report schemas.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date
from math import isclose, isfinite
from pathlib import Path
from typing import Mapping
import xml.etree.ElementTree as ET
import QuantLib as ql
from ingot.adapters.scenario_inputs.exposure_ccs_diagnostic import (
    CCSValuedFlow,
    ExposureCCSDiagnostic,
    price_original_exposure_ccs,
)
from ingot.products.ccs import (
    CCSContract,
    CCSContractBook,
    CCSCoupon,
    CCSPrincipalEvent,
)
from ingot.adapters.product_inputs.ore_ccs import UnsupportedCCSContract, compile_exposure_ccs
from ingot.adapters.scenario_inputs.exposure_ccs_path_types import ExposureCCSPathValues
from ingot.reports.additional_result_schema import (NativeAdditionalResult, NativeAdditionalResultSet)
from ingot.reports.additional_result_serialization import (render_native_additional_results)
from ingot.reports.ore_csv_schema import FLOW_COLUMNS, NA, _csv
from ingot.adapters.report_inputs.exposure_ccs_ledger import _cashflow_rows
from ingot.adapters.report_inputs.exposure_ccs_results import _additional_results, _source_analytics, _source_asof, _source_day_counters
from ingot.adapters.report_inputs.exposure_ccs_types import ExposureCCSReportError, ExposureCCSReportPopulation

def build_original_exposure_ccs_reports(
    ore_xml: Path, *, path_values: ExposureCCSPathValues | None = None,
) -> ExposureCCSReportPopulation:
    """Compute reports and optionally retain already-computed CCS path marks."""
    # Compute raw values before looking at any historical report output.
    try:
        diagnostic = price_original_exposure_ccs(Path(ore_xml))
    except Exception as exc:
        raise ExposureCCSReportError(f"source CCS valuation failed: {exc}") from exc

    entrypoint = Path(ore_xml).resolve()
    try:
        root = ET.fromstring(entrypoint.read_bytes())
        _source_analytics(root)
        asof = _source_asof(root)
        portfolio_xml = (entrypoint.parent / "portfolio_ccs.xml").read_bytes()
        conventions_xml = (entrypoint.parent / "../../Input/conventions.xml").resolve().read_bytes()
        book = compile_exposure_ccs(portfolio_xml, conventions_xml)
    except (OSError, ET.ParseError, UnsupportedCCSContract) as exc:
        raise ExposureCCSReportError(f"cannot bind reports to original CCS source: {exc}") from exc

    hashes = dict(diagnostic.source_sha256)
    if (hashes.get("oreXml") is None
            or hashes.get("portfolio_ccs.xml") != book.source_sha256
            or hashes.get("conventionsFile") != book.fx_convention_sha256):
        raise ExposureCCSReportError("computed CCS values and raw report sources do not share the same hashes")
    day_counters = _source_day_counters(portfolio_xml, book)
    flow_by_trade: dict[str, list[CCSValuedFlow]] = {c.trade_id: [] for c in book.contracts}
    for flow in diagnostic.flows:
        if flow.trade_id not in flow_by_trade:
            raise ExposureCCSReportError(f"computed flow has unknown trade ID {flow.trade_id}")
        flow_by_trade[flow.trade_id].append(flow)

    results = tuple(_additional_results(contract, tuple(flow_by_trade[contract.trade_id]), asof)
                    for contract in book.contracts)
    cashflows = tuple(row for contract in book.contracts
                      for row in _cashflow_rows(contract, tuple(flow_by_trade[contract.trade_id]),
                                                day_counters, asof))
    if len(cashflows) != len(diagnostic.flows):
        raise ExposureCCSReportError("not every computed unpaid coupon or principal has a report row")
    return ExposureCCSReportPopulation(
        diagnostic, tuple(sorted(hashes.items())), results, cashflows, path_values,
    )

def render_original_exposure_ccs_reports(
    population: ExposureCCSReportPopulation,
) -> Mapping[str, str]:
    """Serialize a computed population without reading or copying report files."""
    if not isinstance(population, ExposureCCSReportPopulation):
        raise ExposureCCSReportError("typed source-bound CCS report population required")
    rows = []
    for value in population.cashflows:
        def number(item: float | None, places: int) -> str:
            return NA if item is None else format(item, f".{places}f")

        rows.append({
            "#TradeId": value.trade_id,
            "Type": "Swap",
            "CashflowNo": value.cashflow_no,
            "LegNo": value.leg_no,
            "PayDate": value.payment_date.isoformat(),
            "FlowType": value.flow_type,
            "Amount": number(value.amount, 4),
            "Currency": value.currency,
            "Coupon": number(value.coupon, 10),
            "Accrual": number(value.accrual, 10),
            "AccrualStartDate": value.accrual_start.isoformat() if value.accrual_start else NA,
            "AccrualEndDate": value.accrual_end.isoformat() if value.accrual_end else NA,
            "AccruedAmount": number(value.accrued_amount, 4),
            "fixingDate": value.fixing_date.isoformat() if value.fixing_date else NA,
            "fixingValue": number(value.fixing_value, 10),
            "Notional": number(value.notional, 4),
            "DiscountFactor": number(value.discount_factor, 10),
            "PresentValue": number(value.present_value, 10),
            "FXRate(Local-Base)": number(value.fx_local_to_eur, 10),
            "PresentValue(Base)": number(value.present_value_eur, 10),
            "BaseCurrency": value.base_currency,
            "FloorStrike": NA,
            "CapStrike": NA,
            "FloorVolatility": NA,
            "CapVolatility": NA,
            "EffectiveFloorVolatility": NA,
            "EffectiveCapVolatility": NA,
        })
    return {
        "additional_results.csv": render_native_additional_results(
            population.additional_results, precision=population.additional_results_precision,
        ),
        "flows.csv": _csv(FLOW_COLUMNS, rows),
    }
