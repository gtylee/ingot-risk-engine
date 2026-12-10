"""Original Exposure EUR/USD options and forwards on supplied domestic paths."""
from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from ingot.adapters.report_inputs.exposure_fx_forward import (
    populate_exposure_fx_forward_additional_results,
)
from ingot.adapters.report_inputs.exposure_fx_source import (
    _source_fx_options, _validate_source_portfolio,
)
from ingot.adapters.scenario_inputs.exposure_path_market import (
    ExposurePathMarket,
)
from ingot.adapters.scenario_inputs.exposure_stochastic_path_types import (
    ExposureStochasticPathValues, _path_arrays_fingerprint,
)
from ingot.domain import RunRequest, ValuationContext
from ingot.products.fx_option import FxOptionContract
from ingot.scenario_pricing.domestic_fx_option import price_domestic_fx_option
from ingot.scenario_pricing.domestic_fx import price_domestic_fx_forward
from ingot.simulation.domestic_paths import DOMESTIC_BANK_ACCOUNT, DomesticGaussianPaths
from ingot.simulation.lgm import parameter_fingerprint
from ingot.simulation.multicurrency import MultiCcyLgmParams, model_spec_fingerprint
from ingot.curve_views import curve_fingerprint


def _source_request(market: ExposurePathMarket) -> RunRequest:
    entrypoint = market.assembly.entrypoint
    setup = ET.parse(entrypoint).getroot().find("./Setup")
    if setup is None:
        raise ValueError("source Exposure entrypoint has no Setup block")
    output_parameters = setup.findall("./Parameter[@name='outputPath']")
    if len(output_parameters) > 1:
        raise ValueError("source Exposure Setup has ambiguous outputPath")
    output_name = ((output_parameters[0].text or "").strip()
                   if output_parameters else "Output") or "Output"
    output_path = Path(output_name)
    files = market.assembly.source_files
    input_dir = entrypoint.parent
    case_root = input_dir.parent
    output = (output_path if output_path.is_absolute() else case_root / output_path).resolve()
    return RunRequest(
        ValuationContext(market.assembly.asof, "EUR"), (), input_dir,
        output, files["marketDataFile"], files["fixingDataFile"], files["curveConfigFile"],
        files["conventionsFile"], files["marketConfigFile"], "xois_eur", {},
        ore_file=entrypoint, source_files=files,
    )


def price_exposure_fx_domestic_paths(
    market: ExposurePathMarket,
    paths: DomesticGaussianPaths,
    models: MultiCcyLgmParams,
) -> ExposureStochasticPathValues:
    """Price original FX trades with source positions and outstanding premiums."""
    if not isinstance(market, ExposurePathMarket) or not isinstance(paths, DomesticGaussianPaths):
        raise TypeError("source Exposure market and domestic EUR/USD paths are required")
    market.assert_sources_unchanged()
    assembly = market.assembly
    if (paths.domestic_currency != "EUR" or paths.foreign_currency != "USD"
            or paths.identity.measure != DOMESTIC_BANK_ACCOUNT
            or paths.grid.calendar_dates[0] != assembly.asof
            or paths.grid.model_clock != "ACT/365F"
            or set(models.ir_params) != {"EUR", "USD"}
            or set(models.fx_vols) != {"USD/EUR"}
            or paths.model_spec_fingerprint != model_spec_fingerprint(models)):
        raise ValueError("FX valuation requires original EUR/USD identity and explicit domestic paths")
    for position, currency in enumerate(("EUR", "USD")):
        if (paths.model_fingerprints[position] != parameter_fingerprint(models.ir_params[currency])
                or paths.curve_fingerprints[position] != curve_fingerprint(
                    market.curves[currency], paths.grid.calendar_dates, paths.grid.model_times)):
            raise ValueError("FX source model curve differs from supplied path fingerprint")
    source_spot = assembly.roles["pricing"].local_to_eur("USD")
    if not np.allclose(paths.fx_spot[0], source_spot, rtol=1e-12, atol=0):
        raise ValueError("path EUR-per-USD spot differs from the selected raw EUR/USD quote")
    request = _source_request(market)
    forwards, _portfolio_hash = _validate_source_portfolio(request)
    forward_population = populate_exposure_fx_forward_additional_results(
        replace(request, portfolio=tuple(forwards.values())), assembly=assembly)
    evaluated = {row.trade_id: row for row in forward_population.evaluations}
    option_terms, _option_portfolio_hash = _source_fx_options(request)
    ql_root = ET.parse(assembly.source_files["portfolioFile"]).getroot()
    source_order = tuple((node.get("id", "").strip(),
                          (node.findtext("./TradeType") or "").strip())
                         for node in ql_root.findall("./Trade"))
    expected_ids = {trade_id for trade_id, _ in source_order}
    if (len(source_order) != 5 or len(expected_ids) != 5
            or set(forwards) | {item.trade_id for item in option_terms} != expected_ids):
        raise ValueError("original FX source trade membership or order changed")

    by_id: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    settled: list[str] = []
    expired: list[str] = []
    for trade in forwards.values():
        terms = evaluated[trade.trade_id]
        if terms.maturity <= assembly.asof:
            zeros = np.zeros_like(paths.log_fx_spot)
            by_id[trade.trade_id] = (zeros, zeros)
            settled.append(trade.trade_id)
            continue
        result = price_domestic_fx_forward(trade, terms, paths, models.ir_params,
                                            market.curves)
        by_id[trade.trade_id] = (result.marks, result.paid_cashflows)
    for terms in option_terms:
        contract = FxOptionContract(
            terms.trade_id, terms.expiry, terms.call_put,
            terms.bought_currency, terms.bought_amount,
            terms.sold_currency, terms.sold_amount, terms.position,
            counterparty=terms.counterparty, netting_set=terms.netting_set,
            style=terms.style, settlement=terms.settlement,
            settlement_method=terms.settlement_method,
            settlement_date=terms.settlement_date,
            exercise_dates=terms.exercise_dates,
            premium_amount=terms.premium_amount,
            premium_currency=terms.premium_currency,
            premium_pay_date=terms.premium_pay_date,
        )
        contract.require_cash_at_expiry()
        if contract.maturity > paths.grid.calendar_dates[-1]:
            raise ValueError(
                f"FX option {terms.trade_id} maturity is beyond the supplied path horizon")
        result = price_domestic_fx_option(
            contract, paths, models, market.curves,
            lambda observation, expiry, strike: market.fx_volatility.volatility(
                assembly.asof + timedelta(days=(expiry-observation).days)),
        )
        by_id[terms.trade_id] = (result.marks, result.paid_cashflows)
        if terms.expiry <= assembly.asof:
            expired.append(terms.trade_id)
    if set(by_id) != expected_ids:
        raise ValueError("path valuation did not produce exactly one result per original FX trade")
    marks = {trade_id: by_id[trade_id][0] for trade_id, _kind in source_order}
    paid = {trade_id: by_id[trade_id][1] for trade_id, _kind in source_order}
    return ExposureStochasticPathValues(
        paths.grid.calendar_dates, paths.identity, marks, paid, tuple(settled), tuple(expired),
        tuple(sorted(market.source_sha256.items())), paths.model_spec_fingerprint,
        paths.model_fingerprints, paths.curve_fingerprints,
        _path_arrays_fingerprint(paths),
        "original EUR/USD FX options and forwards on supplied paths; no ORE XVA claim",
    )
