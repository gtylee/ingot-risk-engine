"""Original Exposure cap/floor/collar valuation on supplied EUR/USD paths."""
from __future__ import annotations

from datetime import date
from typing import Mapping

import numpy as np

from ingot.adapters.product_inputs.raw_capfloor import read_raw_usd_capfloor_case
from ingot.adapters.product_inputs.raw_capfloor_pricing import _source_fixings
from ingot.adapters.scenario_inputs.capfloor_market import _constant_variance_source_vol
from ingot.adapters.scenario_inputs.exposure_path_market import ExposurePathMarket
from ingot.adapters.scenario_inputs.exposure_stochastic_path_types import (
    ExposureStochasticPathValues, _path_arrays_fingerprint,
)
from ingot.scenario_pricing.domestic_capfloor import price_domestic_capfloor_paths
from ingot.curve_views import curve_fingerprint
from ingot.simulation.domestic_paths import DOMESTIC_BANK_ACCOUNT, DomesticGaussianPaths
from ingot.simulation.lgm import parameter_fingerprint
from ingot.simulation.multicurrency import MultiCcyLgmParams, model_spec_fingerprint


def price_exposure_capfloor_domestic_paths(
    market: ExposurePathMarket,
    paths: DomesticGaussianPaths,
    models: MultiCcyLgmParams,
    *,
    historical_fixings: Mapping[date, float] | None = None,
) -> ExposureStochasticPathValues:
    """Price the exact original USD cap/floor/collar portfolio into EUR paths.

    Paths and caller-supplied model parameters are explicit inputs. The
    adapter binds their market and FX roles to original raw ORE inputs, prices
    USD optionlets with the raw cubic normal surface, and converts each mark
    and paid amount at that date's EUR-per-USD spot.
    """
    if not isinstance(market, ExposurePathMarket) or not isinstance(paths, DomesticGaussianPaths):
        raise TypeError("source Exposure market and domestic EUR/USD paths are required")
    market.assert_sources_unchanged()
    assembly = market.assembly
    if (assembly.entrypoint.stem != "ore_capfloor"
            or paths.domestic_currency != "EUR" or paths.foreign_currency != "USD"
            or paths.identity.measure != DOMESTIC_BANK_ACCOUNT
            or paths.grid.calendar_dates[0] != assembly.asof
            or paths.grid.model_clock != "ACT/365F"
            or set(models.ir_params) != {"EUR", "USD"}
            or set(models.fx_vols) != {"USD/EUR"}
            or paths.model_spec_fingerprint != model_spec_fingerprint(models)):
        raise ValueError("cap/floor requires original EUR/USD exposure identity and explicit model paths")
    if market.usd_projection is None or assembly.cubic_optionlet_diagnostic is None:
        raise ValueError("source USD3M projection curve and cubic optionlet surface are required")
    curves = market.curves
    for position, currency in enumerate(("EUR", "USD")):
        if (paths.model_fingerprints[position] != parameter_fingerprint(models.ir_params[currency])
                or paths.curve_fingerprints[position] != curve_fingerprint(
                    curves[currency], paths.grid.calendar_dates, paths.grid.model_times)):
            raise ValueError("cap/floor source model curve differs from supplied path fingerprint")
    source_spot = assembly.roles["pricing"].local_to_eur("USD")
    if not np.allclose(paths.fx_spot[0], source_spot, rtol=1e-12, atol=0):
        raise ValueError("path EUR-per-USD spot differs from the selected raw EUR/USD quote")
    case = read_raw_usd_capfloor_case(assembly.entrypoint)
    fixings, _fixing_digest = _source_fixings(case)
    if historical_fixings is not None and dict(historical_fixings) != fixings:
        raise ValueError("historical fixings must exactly match the pinned raw Exposure fixing file")
    if market.capfloor_decay != "ConstantVariance":
        raise ValueError("original cap/floor path pricing supports ConstantVariance only")
    surface = assembly.cubic_optionlet_diagnostic
    values: dict[str, np.ndarray] = {}
    paid: dict[str, np.ndarray] = {}
    for trade in case.trades:
        if not trade.payer:
            raise ValueError("original Exposure cap/floor scope requires payer=true source trades")
        priced = price_domestic_capfloor_paths(
            trade, paths, models, curves, curves["USD"], market.usd_projection,
            lambda observation, fixing, strike: _constant_variance_source_vol(
                surface, case.asof, observation, fixing, strike, market.capfloor_decay),
            fixings,
        )
        if priced.currency != "USD":
            raise ArithmeticError("source cap/floor path kernel returned a non-USD mark")
        # DomesticGaussianPaths quote EUR per USD; this conversion is at the
        # observation/payment date, not at t0.
        values[trade.trade_id] = priced.marks * paths.fx_spot
        paid[trade.trade_id] = priced.paid_cashflows * paths.fx_spot
    return ExposureStochasticPathValues(
        paths.grid.calendar_dates, paths.identity, values, paid, (), (),
        tuple(sorted(market.source_sha256.items())), paths.model_spec_fingerprint,
        paths.model_fingerprints, paths.curve_fingerprints,
        _path_arrays_fingerprint(paths),
        "original Exposure USD cap/floor/collar on supplied EUR-measure rate/FX paths; no ORE XVA claim",
    )
