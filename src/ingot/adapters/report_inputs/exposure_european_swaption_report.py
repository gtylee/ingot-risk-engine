"""Source-bound deterministic gate for the original Exposure EUR swaptions.

This adapter prices only the five European Swaption trades in the pinned
Exposure portfolio.  The other portfolio products and all stochastic
analytics remain explicit exclusions.  Pricing follows ORE's pinned
BlackMultiLegOptionEngine formula with the resolved EUR1D/EUR3M curves and
the configured 2D normal ATM volatility matrix.
"""
from __future__ import annotations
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
from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssemblyError
from ingot.reports.additional_result_schema import (NativeAdditionalResult, NativeAdditionalResultSet)
from ingot.reports.additional_result_serialization import (render_native_additional_results)
from ingot.reports.ore_cashflow import OreCashflowNumberFormat, render_ore_cashflow_report
from ingot.reports.ore_npv import OreNpvNumberFormat, OreNpvReportRow, render_ore_npv_report
from ingot.reports.ore_csv_schema import _maturity_time
from ingot.reports.ore_request import OreReportRequest, OreReportRequestError
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.adapters.report_inputs.exposure_european_swaption_results import _result_sets
from ingot.adapters.report_inputs.exposure_european_swaption_schedule import _ql_date
from ingot.adapters.report_inputs.exposure_european_swaption_source import _contracts, _surface
from ingot.adapters.report_inputs.exposure_european_swaption_types import EuropeanSwaptionContract, EuropeanSwaptionPrice, ExposureEuropeanSwaptionError, ExposureEuropeanSwaptionReport
from ingot.adapters.report_inputs.exposure_european_swaption_valuation import _price_contract

def _render_npv(
    contracts: tuple[EuropeanSwaptionContract, ...],
    prices: tuple[EuropeanSwaptionPrice, ...],
    *,
    asof: date,
) -> str:
    by_id = {price.trade_id: price for price in prices}
    rows: list[OreNpvReportRow] = []
    for contract in contracts:
        value = by_id[contract.trade_id]
        rows.append(OreNpvReportRow(
            trade_id=contract.trade_id, trade_type="Swaption",
            maturity=value.maturity,
            maturity_time=_maturity_time(asof, value.maturity),
            npv_local=value.npv, npv_currency="EUR", npv_base=value.npv,
            base_currency="EUR", notional=contract.notional,
            notional_currency="EUR", notional_base=contract.notional,
            netting_set=contract.netting_set, counterparty=contract.counterparty,
        ))
    return render_ore_npv_report(rows, number_format=OreNpvNumberFormat.SOURCE_FIXED)

def _render_flows(prices: tuple[EuropeanSwaptionPrice, ...]) -> str:
    rows = tuple(row for price in prices for row in price.cashflow_rows)
    return render_ore_cashflow_report(
        rows, number_format=OreCashflowNumberFormat.SOURCE_SIGNIFICANT,
    )

def _analytic_scope(request: OreReportRequest) -> tuple[tuple[str, str], ...]:
    active = request.active_by_name
    expected = {"npv", "cashflow", "curves", "calibration", "simulation", "xva"}
    if set(active) != expected:
        raise ExposureEuropeanSwaptionError("pinned active analytic set differs")
    npv = active["npv"].parameters
    if request.base_currency != "EUR":
        raise ExposureEuropeanSwaptionError(
            f"the pinned European swaption report route supports only EUR base currency, "
            f"not {request.base_currency!r}"
        )
    if (npv.get("additionalResults") != "Y"
            or npv.get("additionalResultsReportPrecision") != "12"
            or npv.get("outputFileName") != "npv.csv"
            or active["cashflow"].parameter("outputFileName") != "flows.csv"):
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
    try:
        root = ET.fromstring(ore_xml.read_bytes())
        request = read_ore_report_request(root)
    except (OSError, ET.ParseError, OreReportRequestError) as exc:
        raise ExposureEuropeanSwaptionError(f"cannot read source ORE report request: {exc}") from exc
    blocked_analytics = _analytic_scope(request)
    try:
        market = assemble_exposure_market(ore_xml)
    except ExposureMarketAssemblyError as exc:
        raise ExposureEuropeanSwaptionError(str(exc)) from exc
    market.assert_sources_unchanged()
    if market.report_request != request:
        raise ExposureEuropeanSwaptionError("source ORE report request changed during market assembly")
    paths = market.source_files
    source_sha256 = dict(market.source_sha256)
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
        blocked_analytics=blocked_analytics,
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
