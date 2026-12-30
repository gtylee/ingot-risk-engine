"""Source-selected original FX market-engine marks on calibrated LGM paths."""
from __future__ import annotations

from dataclasses import replace
from datetime import date
from math import sqrt
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_run_paths import assembly_run_paths
from ingot.adapters.report_inputs.exposure_fx_forward import (
    populate_exposure_fx_forward_additional_results,
)
from ingot.adapters.report_inputs.exposure_fx_source import (
    _source_fx_options, _validate_source_portfolio,
)
from ingot.adapters.scenario_inputs.exposure_linear_calibrated import ExposureLinearCalibratedRun
from ingot.adapters.scenario_inputs.exposure_linear_mark_types import ExposureLinearPortfolioMarks
from ingot.domain import RunRequest, ValuationContext
from ingot.errors import UnsupportedInputError
from ingot.products.fx_option import FxOptionContract
from ingot.scenario_pricing.lgm_fx import price_lgm_fx_forward, price_lgm_fx_option


def price_exposure_lgm_fx(run: ExposureLinearCalibratedRun):
    """Use original source terms, moved market and unmoved ATM vol surface."""
    assembly = run.assembly
    market = run.calibrated_run.pricing_market
    assembly.assert_sources_unchanged()
    if set(assembly.product_types) != {"FxForward", "FxOption"}:
        raise UnsupportedInputError("FX market engine requires the selected FX product portfolio")
    files = assembly.source_files
    paths = assembly_run_paths(assembly)
    request = RunRequest(
        ValuationContext(assembly.asof, market.measure_currency), (),
        paths.input_dir, paths.output_dir,
        files["marketDataFile"], files["fixingDataFile"], files["curveConfigFile"],
        files["conventionsFile"], files["marketConfigFile"],
        assembly.roles["pricing"].selector.selected_configuration, {},
        ore_file=assembly.entrypoint, source_files=files,
    )
    forwards, _ = _validate_source_portfolio(request)
    options, _ = _source_fx_options(request)
    evaluated = populate_exposure_fx_forward_additional_results(
        replace(request, portfolio=tuple(forwards.values())), assembly=assembly,
    ).evaluations
    maturities = {item.trade_id: item.maturity for item in evaluated}
    result = {key: price_lgm_fx_forward(trade, maturities[key], market)
              for key, trade in forwards.items()}
    if assembly.simulation_source.fx_volatility_decay != "ConstantVariance":
        raise UnsupportedInputError("FX market engine requires ConstantVariance vol decay")
    references = assembly.roles["simulation"].selector.objects["FxVolatilities"].values
    for terms in options:
        contract = FxOptionContract(
            terms.trade_id, terms.expiry, terms.call_put, terms.bought_currency,
            terms.bought_amount, terms.sold_currency, terms.sold_amount,
            position=terms.position, counterparty=terms.counterparty,
            netting_set=terms.netting_set, style=terms.style,
            settlement=terms.settlement, settlement_method=terms.settlement_method,
            settlement_date=terms.settlement_date, exercise_dates=terms.exercise_dates,
            premium_amount=terms.premium_amount, premium_currency=terms.premium_currency,
            premium_pay_date=terms.premium_pay_date,
        )
        try:
            contract.require_cash_at_expiry()
        except ValueError as exc:
            raise UnsupportedInputError(str(exc)) from exc
        if contract.maturity > market.paths.grid.calendar_dates[-1]:
            raise UnsupportedInputError(
                f"FX option {terms.trade_id} maturity is beyond the configured LGM path horizon")
        pair, reverse = (contract.bought_currency + contract.sold_currency,
                         contract.sold_currency + contract.bought_currency)
        reference = references.get(pair) or references.get(reverse)
        selected = assembly.available_fx_volatilities.get(reference)
        if selected is None:
            raise UnsupportedInputError("FX option requires its selected source ATM volatility")

        def stddev(today: date, expiry: date, _strike: float) -> float:
            # DynamicBlackVolTermStructure(ConstantVariance) forwards remaining
            # option time to the original term structure, independent of spot.
            time = selected.surface.dayCounter().yearFraction(
                ql.Date.from_date(today),
                ql.Date.from_date(expiry))
            return selected.surface.blackVol(time, 0.0, True) * sqrt(time)

        result[contract.trade_id] = price_lgm_fx_option(contract, market, stddev)
        maturities[contract.trade_id] = contract.maturity
    source_order = tuple(node.get("id") for node in
                         ET.fromstring(files["portfolioFile"].read_bytes()).findall("Trade"))
    if set(result) != set(source_order):
        raise UnsupportedInputError("FX conditional marks do not cover the source portfolio")
    return ExposureLinearPortfolioMarks(
        {key: result[key] for key in source_order}, maturities,
        market.paths.grid.calendar_dates, market.paths.identity, market.paths.model_spec_fingerprint)
