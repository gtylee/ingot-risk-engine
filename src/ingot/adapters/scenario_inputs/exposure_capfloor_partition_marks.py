"""Source cap/floor/collar marks on a shared calibrated scenario market."""
from __future__ import annotations

import numpy as np
import QuantLib as ql

from ingot.adapters.market_inputs.exposure_capfloor_surface import (
    SelectedExposureOptionlets, resolve_exposure_optionlets,
)
from ingot.adapters.scenario_inputs.exposure_linear_mark_types import ExposureLinearPortfolioMarks
from ingot.adapters.product_inputs.exposure_capfloor_terms import (
    ExposureCapFloorPartition, ExposureOvernightCapFloorContract,
)
from ingot.conventions.indices import make_index, resolve_index
from ingot.errors import UnsupportedInputError
from ingot.scenario_pricing.lgm_capfloor import price_lgm_capfloor
from ingot.scenario_pricing.lgm_rate_fixings import LgmIndexFixings, pydate
from ingot.scenario_pricing.lgm_overnight_path_marks import price_overnight_optionlet_path_coupons
from ingot.scenario_pricing.lgm_sticky_swap_paths import LgmStickyDateScenarioView


def _overnight_source_fixings(assembly, contracts, observed):
    """Select only the actual source observations needed by live coupons.

    ``assembly.asof`` is the model/market state date.  Each path row is a
    separate valuation/observation date; observations on or after as-of are
    scenario fixings and must be resolved from that row's market state. The
    source loader deliberately omits an as-of fixing under this lane's policy.
    """
    contracts = tuple(contracts)
    if not contracts:
        return {}
    index_name = contracts[0].index_name
    if any(contract.index_name != index_name for contract in contracts):
        raise UnsupportedInputError("overnight source fixings must share one selected index")
    required = {(index_name, fixing)
                for contract in contracts
                for optionlet in contract.optionlets
                if optionlet.coupon.pay_date > assembly.asof
                for fixing in optionlet.coupon.fixing_dates
                if fixing < assembly.asof}
    selected = {key: value for key, value in observed.items() if key in required}
    if set(selected) != required:
        missing = sorted(required - set(selected))
        raise UnsupportedInputError(
            f"raw source is missing required historical {index_name} observations: {missing}")
    return {day: value for (name, day), value in selected.items() if name == index_name}


def _validate_overnight_scenario_source(assembly, market, contract, selected_surface):
    """Bind ON observation marks to the raw-selected curve and model date."""
    if (market.paths.identity.clock_reference_date != assembly.asof
            or market.paths.grid.calendar_dates[0] != assembly.asof):
        raise UnsupportedInputError(
            "overnight cap/floor model state date differs from the raw market as-of date")
    selection = assembly.roles["pricing"].selector.objects["IndexForwardingCurves"]
    selected_reference = selection.values.get(contract.index_name)
    binding = market.projection_curves.get(contract.index_name)
    if (not selected_reference or binding is None
            or binding.reference != selected_reference
            or binding.currency != contract.currency):
        raise UnsupportedInputError(
            f"overnight cap/floor scenario state is not bound to the raw {contract.index_name} projection curve")
    pricing_objects = assembly.roles["pricing"].selector.objects
    simulation_objects = assembly.roles["simulation"].selector.objects
    pricing_volatilities = pricing_objects.get("CapFloorVolatilities")
    simulation_volatilities = simulation_objects.get("CapFloorVolatilities")
    selected_surface_reference = (pricing_volatilities.values.get(contract.currency)
                                  if pricing_volatilities is not None else None)
    simulation_surface_reference = (simulation_volatilities.values.get(contract.currency)
                                    if simulation_volatilities is not None else None)
    simulation_projection = simulation_objects["IndexForwardingCurves"].values.get(contract.index_name)
    surface = (selected_surface.optionlet_surface
               if isinstance(selected_surface, SelectedExposureOptionlets) else None)
    if (not isinstance(selected_surface, SelectedExposureOptionlets)
            or selected_surface.index != contract.index_name
            or selected_surface.currency != contract.currency
            or selected_surface.asof != assembly.asof
            or selected_surface.reference != selected_surface_reference
            or selected_surface.reference != simulation_surface_reference
            or selected_surface.projection_reference != selected_reference
            or selected_surface.projection_reference != simulation_projection
            or not selected_surface.source_quote_keys
            or surface is None or surface.index != contract.index_name):
        raise UnsupportedInputError(
            f"overnight cap/floor surface is not bound to the raw {contract.index_name} market state")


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
            if isinstance(contract, ExposureOvernightCapFloorContract):
                selected_surface = surfaces[index]
                _validate_overnight_scenario_source(assembly, market, contract, selected_surface)
                surface = selected_surface.optionlet_surface
                same_index = tuple(item for item in book.path_contracts
                    if isinstance(item, ExposureOvernightCapFloorContract)
                    and item.index_name == index)
                history = _overnight_source_fixings(assembly, same_index, observed)
            else:
                history = {day: value for (name,day),value in observed.items()
                           if name == index and day <= assembly.asof}
            by_index[index] = LgmIndexFixings(market,index,ql_index,history,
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


def price_exposure_capfloor_sticky_date_closeout_marks(run,book: ExposureCapFloorPartition,
                                                        closeout_grid):
    """Price optionlets on closeout curves with FixingManager state frozen at default."""
    assembly,market=run.assembly,run.calibrated_run.pricing_market
    if (not isinstance(book,ExposureCapFloorPartition)
            or book.source_sha256!=assembly.source_sha256["portfolioFile"]
            or getattr(closeout_grid,"mode",None)!="StickyDate"):
        raise UnsupportedInputError("StickyDate cap/floor route requires exact source book and grid")
    if any(isinstance(contract, ExposureOvernightCapFloorContract) for contract in book.path_contracts):
        raise UnsupportedInputError("StickyDate closeout is not supported for overnight cap/floor")
    surfaces=resolve_exposure_optionlets(assembly,book.path_contracts)
    observed=book.observed_fixings
    dates=market.paths.grid.calendar_dates
    row_by_date={day:row for row,day in enumerate(dates)}
    result={contract.trade_id:np.zeros((len(dates),len(market.paths.path_ids)),dtype=float)
            for contract in book.path_contracts}
    maturities={}
    for contract in book.path_contracts:
        schedule=ql.Schedule(ql.Date.from_date(contract.start),ql.Date.from_date(contract.end),
            ql.Period(contract.tenor),contract.calendar,contract.schedule_convention,
            contract.term_convention,contract.schedule_rule,contract.end_of_month)
        maturities[contract.trade_id]=pydate(contract.calendar.adjust(schedule[-1],
            contract.payment_convention))
    for default_date,closeout_date in closeout_grid.valuation_to_close_out:
        closeout_row=row_by_date[closeout_date]
        view=LgmStickyDateScenarioView(market,closeout_date)
        by_index={}
        for contract in book.path_contracts:
            index_name=contract.index_name
            if index_name not in by_index:
                history={day:value for (name,day),value in observed.items()
                         if name==index_name and day<=assembly.asof}
                by_index[index_name]=LgmIndexFixings(market,index_name,
                    make_index(index_name,override=contract.index_override),history,
                    asof_update_policy="scenario_backfill",scenario_market=view)
            marks=price_lgm_capfloor(contract,view,by_index[index_name],
                                      surfaces[index_name].stddev)
            result[contract.trade_id][closeout_row]=marks[row_by_date[default_date]]
    assembly.assert_sources_unchanged()
    return ExposureLinearPortfolioMarks(result,maturities,dates,
        market.paths.identity,market.paths.model_spec_fingerprint)
