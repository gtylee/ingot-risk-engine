"""Portfolio adapter for source-bound Exposure cap/floor path pricing."""
from datetime import date
from typing import Mapping
from ingot.simulation import LGMParams, ScenarioPaths
from ingot.adapters.scenario_inputs.capfloor_types import CapFloorPathValues
from ingot.adapters.scenario_inputs.capfloor_pricing import price_capfloor_paths
from ingot.adapters.scenario_inputs.capfloor_market import exposure_capfloor_scenario_curves

def price_exposure_capfloor_paths(assembly, paths: ScenarioPaths,
                                  params: LGMParams,
                                  *, historical_fixings: Mapping[date,float] | None = None
                                  ) -> tuple[CapFloorPathValues,...]:
    """Price all original Exposure cap/floor/collar trades on one path set."""
    from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
    from ingot.adapters.product_inputs.raw_capfloor import read_raw_usd_capfloor_case
    if not isinstance(assembly, ExposureMarketAssembly):
        raise TypeError("source-bound Exposure market assembly required")
    case = read_raw_usd_capfloor_case(assembly.entrypoint)
    from ingot.adapters.product_inputs.raw_capfloor_pricing import _source_fixings
    source_fixings, _fixings_digest = _source_fixings(case)
    if (historical_fixings is not None
            and dict(historical_fixings) != source_fixings):
        raise ValueError("historical fixings must exactly match the pinned raw source file")
    surface = assembly.cubic_optionlet_diagnostic
    if surface is None:
        raise ValueError("raw source cubic optionlet surface is required")
    discount,projection = exposure_capfloor_scenario_curves(
        assembly,paths.grid.calendar_dates)
    return tuple(price_capfloor_paths(case,trade.trade_id,paths,discount,projection,
        params,surface,historical_fixings=source_fixings) for trade in case.trades)
