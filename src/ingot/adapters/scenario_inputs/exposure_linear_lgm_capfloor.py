"""Source-selected cap/floor market-engine marks on calibrated LGM paths."""
from __future__ import annotations

from datetime import date

import QuantLib as ql
from math import sqrt

from ingot.adapters.product_inputs.raw_capfloor import (
    read_capfloor_vol_decay, read_raw_usd_capfloor_case,
)
from ingot.adapters.product_inputs.raw_capfloor_pricing import _source_fixings
from ingot.adapters.scenario_inputs.capfloor_market import _constant_variance_source_vol
from ingot.adapters.scenario_inputs.exposure_linear_calibrated import ExposureLinearCalibratedRun
from ingot.adapters.scenario_inputs.exposure_linear_mark_types import ExposureLinearPortfolioMarks
from ingot.conventions.indices import make_index
from ingot.errors import UnsupportedInputError
from ingot.scenario_pricing.lgm_capfloor import price_lgm_capfloor
from ingot.scenario_pricing.lgm_rate_fixings import LgmIndexFixings, pydate


def price_exposure_lgm_capfloor(run: ExposureLinearCalibratedRun):
    assembly = run.assembly
    market = run.calibrated_run.pricing_market
    assembly.assert_sources_unchanged()
    if set(assembly.product_types) != {"CapFloor"}:
        raise UnsupportedInputError("cap/floor market engine requires the selected CapFloor portfolio")
    case = read_raw_usd_capfloor_case(assembly.entrypoint)
    simulation_file, decay = read_capfloor_vol_decay(case)
    if (simulation_file != assembly.source_files["simulationFile"]
            or decay != "ConstantVariance" or assembly.cubic_optionlet_diagnostic is None):
        raise UnsupportedInputError("cap/floor requires selected cubic optionlets and ConstantVariance")
    history, _ = _source_fixings(case)
    surface = assembly.cubic_optionlet_diagnostic

    def stddev(today: date, fixing: date, strike: float) -> float:
        return _constant_variance_source_vol(
            surface, case.asof, today, fixing, strike, decay) * sqrt((fixing-today).days/365)

    indices = {}
    result = {}
    maturities = {}
    for contract in case.trades:
        if not contract.payer:
            raise UnsupportedInputError("selected original CapFloor adapter requires payer terms")
        if contract.index_name not in indices:
            indices[contract.index_name] = LgmIndexFixings(
                market, contract.index_name,
                make_index(contract.index_name, override=contract.index_override), history)
        schedule = ql.Schedule(
            ql.Date.from_date(contract.start), ql.Date.from_date(contract.end),
            ql.Period(contract.tenor), contract.calendar, contract.schedule_convention,
            contract.term_convention, contract.schedule_rule, contract.end_of_month)
        maturities[contract.trade_id] = pydate(contract.calendar.adjust(
            schedule[-1], contract.payment_convention))
        result[contract.trade_id] = price_lgm_capfloor(
            contract, market, indices[contract.index_name], stddev)
    return ExposureLinearPortfolioMarks(
        result, maturities, market.paths.grid.calendar_dates,
        market.paths.identity, market.paths.model_spec_fingerprint)
