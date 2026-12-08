"""Compose source cap/floor and term IRS marks on one calibrated scenario identity."""
from __future__ import annotations

import QuantLib as ql

from ingot.adapters.ore_swap_portfolio import parse_global_fixings
from ingot.adapters.product_inputs.exposure_capfloor_terms import compile_mixed_capfloor_portfolio
from ingot.adapters.market_inputs.exposure_capfloor_surface import resolve_exposure_optionlets
from ingot.adapters.scenario_inputs.exposure_linear_mark_types import ExposureLinearPortfolioMarks
from ingot.conventions.indices import make_index
from ingot.errors import UnsupportedInputError
from ingot.scenario_pricing.lgm_capfloor import price_lgm_capfloor
from ingot.scenario_pricing.lgm_rate_fixings import LgmIndexFixings, pydate
from ingot.scenario_pricing.lgm_swap_paths import build_lgm_swap_path_bindings, price_lgm_swap_path_marks


def price_exposure_mixed_capfloor(run):
    assembly = run.assembly
    market = run.calibrated_run.pricing_market
    book = compile_mixed_capfloor_portfolio(assembly)
    surfaces = resolve_exposure_optionlets(assembly, book.path_contracts)
    observed = parse_global_fixings(assembly.source_files["fixingDataFile"].read_text())
    by_index = {}
    result, maturities = {}, {}
    for contract in book.path_contracts:
        index = contract.index_name
        if index not in by_index:
            by_index[index] = LgmIndexFixings(market,index,make_index(index,override=contract.index_override),
                {day: value for (name,day),value in observed.items() if name == index and day <= assembly.asof})
        schedule = ql.Schedule(ql.Date.from_date(contract.start), ql.Date.from_date(contract.end),
            ql.Period(contract.tenor), contract.calendar, contract.schedule_convention,
            contract.term_convention, contract.schedule_rule, contract.end_of_month)
        maturities[contract.trade_id] = pydate(contract.calendar.adjust(schedule[-1],contract.payment_convention))
        result[contract.trade_id] = price_lgm_capfloor(contract,market,by_index[index],surfaces[index].stddev)
    swap = book.swaps
    local = price_lgm_swap_path_marks(build_lgm_swap_path_bindings(swap.cashflows,market,
        ibor_indices=swap.ibor_indices, fixing_days_by_leg=swap.fixing_days_by_leg,
        observed_fixings=swap.observed_fixings))
    if (local.identity != market.paths.identity or local.dates != market.paths.grid.calendar_dates
            or local.model_spec_fingerprint != market.paths.model_spec_fingerprint
            or set(local.marks) & set(result)):
        raise UnsupportedInputError("mixed cap/floor and IRS marks do not share one source identity")
    result.update(local.marks)
    maturities.update({trade.trade_id:max(row.pay_date for row in swap.cashflows if row.trade_id == trade.trade_id)
                       for trade in swap.trades})
    assembly.assert_sources_unchanged()
    return ExposureLinearPortfolioMarks({key:result[key] for key in book.trade_ids},maturities,
        market.paths.grid.calendar_dates, market.paths.identity, market.paths.model_spec_fingerprint)
