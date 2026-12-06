"""Source-selected entrypoint for the bounded original Exposure path adapters."""
from __future__ import annotations

from ingot.adapters.scenario_inputs.exposure_capfloor_paths import (
    price_exposure_capfloor_domestic_paths,
)
from ingot.adapters.scenario_inputs.exposure_fx_paths import price_exposure_fx_domestic_paths
from ingot.adapters.scenario_inputs.exposure_path_market import ExposurePathMarket
from ingot.adapters.scenario_inputs.exposure_scenario_context import ExposureScenarioContext
from ingot.adapters.scenario_inputs.exposure_stochastic_path_types import ExposureStochasticPathValues


def price_original_exposure_paths(
    context: ExposureScenarioContext,
) -> ExposureStochasticPathValues:
    """Value a configured product set on one coherent market and path context."""
    if not isinstance(context, ExposureScenarioContext):
        raise TypeError("a resolved ExposureScenarioContext is required")
    market = context.market
    if not isinstance(market, ExposurePathMarket):
        raise TypeError("cap/floor and FX path valuation require their configured market binding")
    market.assert_sources_unchanged()
    products = set(market.assembly.product_types)
    if products == {"CapFloor"}:
        return price_exposure_capfloor_domestic_paths(
            market, context.paths, context.models,
            historical_fixings=context.historical_fixings,
        )
    if products == {"FxForward", "FxOption"}:
        if context.historical_fixings is not None:
            raise ValueError("raw Exposure FX path valuation does not accept rate fixings")
        return price_exposure_fx_domestic_paths(market, context.paths, context.models)
    raise ValueError(f"unsupported configured Exposure path product set: {sorted(products)}")
