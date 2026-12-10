"""Source cap/floor/collar marks on a shared calibrated scenario market."""
from __future__ import annotations

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_capfloor_surface import resolve_exposure_optionlets
from ingot.adapters.scenario_inputs.exposure_linear_mark_types import ExposureLinearPortfolioMarks
from ingot.adapters.product_inputs.exposure_capfloor_terms import (
    ExposureCapFloorPartition, ExposureOvernightCapFloorContract,
)
from ingot.conventions.indices import make_index, resolve_index
from ingot.errors import UnsupportedInputError
from ingot.scenario_pricing.lgm_capfloor import price_lgm_capfloor
from ingot.scenario_pricing.lgm_rate_fixings import LgmIndexFixings, pydate
from ingot.scenario_pricing.lgm_overnight_path_marks import price_overnight_optionlet_path_coupons


def price_exposure_capfloor_partition(run, book: ExposureCapFloorPartition):
    assembly = run.assembly
    market = run.calibrated_run.pricing_market
    if book.source_sha256 != assembly.source_sha256["portfolioFile"]:
        raise UnsupportedInputError("cap/floor partition differs from calibrated source")
    surfaces = resolve_exposure_optionlets(assembly, book.path_contracts)
    observed = book.observed_fixings
    by_index = {}
    overnight_optionlets = []
    overnight_surfaces = {}
    result, maturities = {}, {}
    for contract in book.path_contracts:
        index = contract.index_name
        if index not in by_index:
            convention = resolve_index(index) if isinstance(contract, ExposureOvernightCapFloorContract) else None
            ql_index = (make_index(index)
                        if convention is not None and convention.overnight else
                        make_index(index,tenor=contract.tenor,override=contract.index_override))
            by_index[index] = LgmIndexFixings(market,index,ql_index,
                {day: value for (name,day),value in observed.items() if name == index and day <= assembly.asof},
                asof_update_policy="scenario_backfill")
        if isinstance(contract, ExposureOvernightCapFloorContract):
            overnight_optionlets.extend(contract.optionlets)
            overnight_surfaces[index] = surfaces[index].optionlet_surface
            maturities[contract.trade_id] = max(item.coupon.pay_date for item in contract.optionlets)
            continue
        schedule = ql.Schedule(ql.Date.from_date(contract.start), ql.Date.from_date(contract.end),
            ql.Period(contract.tenor), contract.calendar, contract.schedule_convention,
            contract.term_convention, contract.schedule_rule, contract.end_of_month)
        maturities[contract.trade_id] = pydate(contract.calendar.adjust(schedule[-1],contract.payment_convention))
        selected = surfaces[index]
        result[contract.trade_id] = price_lgm_capfloor(
            contract,market,by_index[index],selected.stddev,
            volatility_type=selected.volatility_type,displacement=selected.displacement)
    if overnight_optionlets:
        result.update(price_overnight_optionlet_path_coupons(
            overnight_optionlets, market.paths.grid.calendar_dates, market, by_index,
            overnight_surfaces))
    assembly.assert_sources_unchanged()
    return ExposureLinearPortfolioMarks(result,maturities,
        market.paths.grid.calendar_dates, market.paths.identity, market.paths.model_spec_fingerprint)
