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
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.ore_exposure_market import assemble_exposure_market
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
from ingot.reports.ore_cashflow import OreCashflowNumberFormat, render_ore_cashflow_report
from ingot.adapters.report_inputs.exposure_ccs_ledger import _cashflow_rows
from ingot.adapters.report_inputs.exposure_ccs_results import _additional_results, _source_analytics, _source_asof, _source_day_counters
from ingot.adapters.report_inputs.exposure_ccs_types import ExposureCCSReportError, ExposureCCSReportPopulation

def build_original_exposure_ccs_reports(
    ore_xml: Path, *, path_values: ExposureCCSPathValues | None = None,
    market: ExposureMarketAssembly | None = None,
    book: CCSContractBook | None = None,
) -> ExposureCCSReportPopulation:
    """Compute reports and optionally retain already-computed CCS path marks."""
    entrypoint = Path(ore_xml).resolve()
    try:
        root = ET.fromstring(entrypoint.read_bytes())
        report_request = _source_analytics(root)
        asof = _source_asof(root)
        market = market or assemble_exposure_market(entrypoint)
        if market.asof != asof or market.report_request != report_request:
            raise ExposureCCSReportError("CCS report date or request differs from source market")
        portfolio_xml = market.source_files["portfolioFile"].read_bytes()
        conventions_xml = market.source_files["conventionsFile"].read_bytes()
        book = book or compile_exposure_ccs(portfolio_xml, conventions_xml)
    except OSError as exc:
        raise ExposureCCSReportError(f"source CCS valuation failed: {exc}") from exc
    except (ET.ParseError, UnsupportedCCSContract) as exc:
        raise ExposureCCSReportError(f"cannot bind reports to original CCS source: {exc}") from exc

    # Validate the configured report capability before running the valuation.
    try:
        diagnostic = price_original_exposure_ccs(entrypoint, market=market, book=book)
    except Exception as exc:
        raise ExposureCCSReportError(f"source CCS valuation failed: {exc}") from exc

    hashes = dict(diagnostic.source_sha256)
    if (hashes.get("oreXml") is None
            or hashes.get("portfolioFile") != book.source_sha256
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
    base_currency = report_request.base_currency
    if base_currency is None or base_currency != diagnostic.base_currency:
        raise ExposureCCSReportError("raw CCS report request must configure NPV baseCurrency")
    cashflows = tuple(row for contract in book.contracts
                      for row in _cashflow_rows(contract, tuple(flow_by_trade[contract.trade_id]),
                                                day_counters, asof,
                                                base_currency))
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
    return {
        "additional_results.csv": render_native_additional_results(
            population.additional_results, precision=population.additional_results_precision,
        ),
        "flows.csv": render_ore_cashflow_report(
            population.cashflows, number_format=OreCashflowNumberFormat.SOURCE_FIXED,
        ),
    }
