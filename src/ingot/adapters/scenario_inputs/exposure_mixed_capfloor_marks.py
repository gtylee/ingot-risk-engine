"""Compose source cap/floor and term IRS marks on one calibrated scenario identity."""
from __future__ import annotations

import QuantLib as ql

from ingot.adapters.product_inputs.exposure_capfloor_terms import compile_mixed_capfloor_portfolio
from ingot.adapters.market_inputs.exposure_capfloor_surface import resolve_exposure_optionlets
from ingot.adapters.scenario_inputs.exposure_linear_mark_types import ExposureLinearPortfolioMarks
from ingot.adapters.product_inputs.exposure_capfloor_terms import ExposureCapFloorPartition
from ingot.adapters.scenario_inputs.exposure_portfolio_mark_composition import merge_exposure_partition_marks, price_exposure_term_swap_marks
from ingot.conventions.indices import make_index
from ingot.errors import UnsupportedInputError
from ingot.scenario_pricing.lgm_capfloor import price_lgm_capfloor
from ingot.scenario_pricing.lgm_rate_fixings import LgmIndexFixings, pydate


def price_exposure_capfloor_partition(run, book: ExposureCapFloorPartition):
    assembly = run.assembly
    market = run.calibrated_run.pricing_market
    if book.source_sha256 != assembly.source_sha256["portfolioFile"]:
        raise UnsupportedInputError("cap/floor partition differs from calibrated source")
    surfaces = resolve_exposure_optionlets(assembly, book.path_contracts)
    observed = book.observed_fixings
    by_index = {}
    result, maturities = {}, {}
    for contract in book.path_contracts:
        index = contract.index_name
        if index not in by_index:
            by_index[index] = LgmIndexFixings(market,index,make_index(index,override=contract.index_override),
                {day: value for (name,day),value in observed.items() if name == index and day <= assembly.asof},
                asof_update_policy="scenario_backfill")
        schedule = ql.Schedule(ql.Date.from_date(contract.start), ql.Date.from_date(contract.end),
            ql.Period(contract.tenor), contract.calendar, contract.schedule_convention,
            contract.term_convention, contract.schedule_rule, contract.end_of_month)
        maturities[contract.trade_id] = pydate(contract.calendar.adjust(schedule[-1],contract.payment_convention))
        result[contract.trade_id] = price_lgm_capfloor(contract,market,by_index[index],surfaces[index].stddev)
    assembly.assert_sources_unchanged()
    return ExposureLinearPortfolioMarks(result,maturities,
        market.paths.grid.calendar_dates, market.paths.identity, market.paths.model_spec_fingerprint)


def price_exposure_mixed_capfloor(run):
    book = compile_mixed_capfloor_portfolio(run.assembly)
    return merge_exposure_partition_marks(run, book.trade_ids, (
        price_exposure_capfloor_partition(run, book.capfloor),
        price_exposure_term_swap_marks(run, book.swaps),
    ))
