"""Source-selected entrypoint for the bounded original Exposure path adapters."""
from __future__ import annotations

from datetime import date
from typing import Mapping

from ingot.adapters.scenario_inputs.exposure_capfloor_paths import (
    price_exposure_capfloor_domestic_paths,
)
from ingot.adapters.scenario_inputs.exposure_fx_paths import price_exposure_fx_domestic_paths
from ingot.adapters.scenario_inputs.exposure_path_market import ExposurePathMarket
from ingot.adapters.scenario_inputs.exposure_stochastic_path_types import ExposureStochasticPathValues
from ingot.simulation.domestic_paths import DomesticGaussianPaths
from ingot.simulation.multicurrency import MultiCcyLgmParams


def price_original_exposure_paths(
    market: ExposurePathMarket,
    paths: DomesticGaussianPaths,
    models: MultiCcyLgmParams,
    *,
    historical_fixings: Mapping[date, float] | None = None,
) -> ExposureStochasticPathValues:
    """Value the original capfloor or FX entrypoint's full pathwise trade set."""
    if not isinstance(market, ExposurePathMarket):
        raise TypeError("source-bound Exposure path market is required")
    market.assert_sources_unchanged()
    case = market.assembly.entrypoint.stem
    if case == "ore_capfloor":
        return price_exposure_capfloor_domestic_paths(
            market, paths, models, historical_fixings=historical_fixings)
    if case == "ore_fx":
        if historical_fixings is not None:
            raise ValueError("raw Exposure FX path valuation does not accept rate fixings")
        return price_exposure_fx_domestic_paths(market, paths, models)
    raise ValueError("only original ore_capfloor.xml or ore_fx.xml path inputs are supported")
