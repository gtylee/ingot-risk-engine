"""Source-bound deterministic gate for the original Exposure EUR swaptions.

This adapter prices only the five European Swaption trades in the pinned
Exposure portfolio.  The other portfolio products and all stochastic
analytics remain explicit exclusions.  Pricing follows ORE's pinned
BlackMultiLegOptionEngine formula with the resolved EUR1D/EUR3M curves and
the configured 2D normal ATM volatility matrix.
"""
from __future__ import annotations
import csv
import io
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
import QuantLib as ql
from ingot.market_builders.exposure_assembly import assemble_exposure_market
from ingot.reports.additional_result_schema import (NativeAdditionalResult, NativeAdditionalResultSet)
from ingot.reports.additional_result_serialization import (render_native_additional_results)
from ingot.reports.ore_csv_schema import FLOW_COLUMNS, NPV_COLUMNS, NA, _maturity_time
from ingot.adapters.report_inputs.exposure_european_swaption_results import _result_sets
from ingot.adapters.report_inputs.exposure_european_swaption_schedule import _ql_date
from ingot.adapters.report_inputs.exposure_european_swaption_source import _check_source_identities, _contracts, _read_setup_paths, _surface
from ingot.adapters.report_inputs.exposure_european_swaption_types import EuropeanSwaptionContract, EuropeanSwaptionPrice, ExposureEuropeanSwaptionError, ExposureEuropeanSwaptionReport
from ingot.adapters.report_inputs.exposure_european_swaption_valuation import _price_contract

def _render_npv(
    contracts: tuple[EuropeanSwaptionContract, ...],
    prices: tuple[EuropeanSwaptionPrice, ...],
    *,
    asof: date,
) -> str:
    by_id = {price.trade_id: price for price in prices}
    rows: list[tuple[object, ...]] = []
    for contract in contracts:
        value = by_id[contract.trade_id]
        rows.append((
            contract.trade_id,
            "Swaption",
            value.maturity.isoformat(),
            f"{_maturity_time(asof, value.maturity):.6f}",
            f"{value.npv:.6f}",
            "EUR",
            f"{value.npv:.6f}",
            "EUR",
            f"{contract.notional:.2f}",
            "EUR",
            f"{contract.notional:.2f}",
            contract.netting_set,
            contract.counterparty,
        ))
    return _render_csv(NPV_COLUMNS, rows)

def _render_flows(prices: tuple[EuropeanSwaptionPrice, ...]) -> str:
    rows: list[tuple[object, ...]] = []
    for price in prices:
        for item in price.cashflow_rows:
            rows.append(tuple(
                (item[column] if item[column] == NA else f"{float(item[column]):.15g}")
                if column in {"Amount", "Coupon", "Accrual", "AccruedAmount", "Notional",
                              "DiscountFactor", "PresentValue", "FXRate(Local-Base)",
                              "PresentValue(Base)"}
                else item[column]
                for column in FLOW_COLUMNS
            ))
    return _render_csv(FLOW_COLUMNS, rows)

def _render_csv(columns: tuple[str, ...], rows: list[tuple[object, ...]]) -> str:
    """Write a native CSV header verbatim (including its existing # marker)."""
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    return stream.getvalue()

def _analytic_scope(root: ET.Element) -> tuple[tuple[str, str], ...]:
    analytics = root.findall("./Analytics/Analytic")
    active: dict[str, dict[str, str]] = {}
    for node in analytics:
        kind = node.get("type", "").strip()
        fields: dict[str, str] = {}
        for p in node.findall("./Parameter"):
            name = p.get("name", "").strip()
            if not name or name in fields:
                raise ExposureEuropeanSwaptionError("duplicate or empty analytic parameter")
            fields[name] = (p.text or "").strip()
        if fields.get("active", "N").upper() == "Y":
            if not kind or kind in active:
                raise ExposureEuropeanSwaptionError("active analytics must have unique types")
            active[kind] = fields
    expected = {"npv", "cashflow", "curves", "calibration", "simulation", "xva"}
    if set(active) != expected:
        raise ExposureEuropeanSwaptionError("pinned active analytic set differs")
    npv = active["npv"]
    if (npv.get("baseCurrency") != "EUR" or npv.get("additionalResults") != "Y"
            or npv.get("additionalResultsReportPrecision") != "12"
            or npv.get("outputFileName") != "npv.csv"
            or active["cashflow"].get("outputFileName") != "flows.csv"):
        raise ExposureEuropeanSwaptionError("pinned NPV/cashflow report request differs")
    return (
        ("curves", "The selected curves report also requests calibration-helper rows; only EUR pricing curves are built here."),
        ("calibration", "Swaption model calibration is not implemented in this deterministic market-volatility report."),
        ("simulation", "Scenario generation and exposure valuation are not implemented in this European subset."),
        ("xva", "Portfolio-wide netting, collateral, credit and XVA analytics are not implemented."),
    )

def _build_exposure_european_swaption_report(ore_xml: Path) -> ExposureEuropeanSwaptionReport:
    """Price the pinned raw European subset and return subset CSVs plus provenance.

    The return values are deliberately named subset reports, not replacements
    for the active whole-portfolio ``npv.csv`` and ``flows.csv`` files.
    """
    ore_xml = Path(ore_xml).resolve()
    root, paths = _read_setup_paths(ore_xml)
    source_sha256 = _check_source_identities(paths)
    # Reuse the independently checked source market builders and resolved
    # pricing role; no curve name is treated as evidence without this closure.
    market = assemble_exposure_market(ore_xml)
    if market.asof != date(2016, 2, 5):
        raise ExposureEuropeanSwaptionError("only the pinned 2016-02-05 Exposure valuation date is supported")
    role = market.roles.get("pricing")
    if role is None or role.selector.selected_configuration != "xois_eur":
        raise ExposureEuropeanSwaptionError("the original xois_eur pricing configuration is required")
    discount_id = role.selector.objects["DiscountingCurves"].values.get("EUR")
    projection_id = role.selector.objects["IndexForwardingCurves"].values.get("EUR-EURIBOR-3M")
    if (discount_id != "Yield/EUR/EUR1D"
            or projection_id != "Yield/EUR/EUR3M"):
        raise ExposureEuropeanSwaptionError("resolved EUR discount or EUR3M projection source differs")
    try:
        discount_curve = role.discount_curves["EUR"]
        projection_curve = role.index_curves["EUR-EURIBOR-3M"]
    except KeyError as exc:
        raise ExposureEuropeanSwaptionError("source-built EUR1D and EUR3M curves are required") from exc
    asof = market.asof
    q_asof = _ql_date(asof)
    discount = ql.YieldTermStructureHandle(discount_curve)
    projection = ql.YieldTermStructureHandle(projection_curve)
    if discount.referenceDate() != q_asof or projection.referenceDate() != q_asof:
        raise ExposureEuropeanSwaptionError("source curve reference dates must equal ORE asof")
    mapping = role.selector.objects["SwaptionVolatilities"].values
    vol_ref = mapping.get("EUR")
    if vol_ref != "SwaptionVolatility/EUR/EUR_SW_N":
        raise ExposureEuropeanSwaptionError("pricing role does not select EUR_SW_N")
    volatility, quote_key_sha256, quote_count = _surface(
        paths["curveConfigFile"], paths["marketDataFile"], asof, "EUR_SW_N",
    )
    if quote_count != 14 * 11:
        raise ExposureEuropeanSwaptionError("the configured 14 by 11 ATM normal quote grid is incomplete")
    contracts, unsupported = _contracts(paths["portfolioFile"], asof)
    settings = ql.Settings.instance()
    original_evaluation_date = settings.evaluationDate
    settings.evaluationDate = q_asof
    try:
        prices = tuple(_price_contract(
            contract,
            asof=asof,
            discount=discount,
            projection=projection,
            volatility=volatility,
        ) for contract in contracts)
    except (RuntimeError, TypeError, StopIteration) as exc:
        raise ExposureEuropeanSwaptionError("QuantLib could not price the supported source swaption subset") from exc
    finally:
        settings.evaluationDate = original_evaluation_date
    return ExposureEuropeanSwaptionReport(
        asof=asof,
        prices=prices,
        unsupported_trade_ids=unsupported,
        blocked_analytics=_analytic_scope(root),
        source_sha256=source_sha256,
        pricing_configuration=role.selector.selected_configuration,
        discount_curve_reference=discount_id,
        projection_curve_reference=projection_id,
        volatility_curve_reference=vol_ref,
        volatility_quote_count=quote_count,
        quote_key_sha256=quote_key_sha256,
        npv_csv=_render_npv(contracts, prices, asof=asof),
        cashflows_csv=_render_flows(prices),
        additional_results_csv=render_native_additional_results(
            _result_sets(contracts, prices, asof=asof), precision=12,
        ),
    )

def build_exposure_european_swaption_report(ore_xml: Path) -> ExposureEuropeanSwaptionReport:
    """Build the pinned report under ORE's source QuantLib coupon convention.

    QuantLib exposes the Ibor coupon convention as process-global state. ORE's
    pinned source uses the legacy at-par convention; hold that setting across
    source market construction and pricing, and restore both it and the caller's
    evaluation date even if report construction fails.
    """
    settings = ql.Settings.instance()
    original_evaluation_date = settings.evaluationDate
    original_at_par_mode = bool(ql.IborCoupon.usingAtParCoupons())
    try:
        ql.IborCoupon.createAtParCoupons()
        return _build_exposure_european_swaption_report(ore_xml)
    finally:
        settings.evaluationDate = original_evaluation_date
        if original_at_par_mode:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()
