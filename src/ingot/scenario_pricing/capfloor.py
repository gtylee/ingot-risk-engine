"""Compatibility facade for the bounded USD cap/floor path diagnostic."""
from ingot.scenario_pricing.capfloor_types import CapFloorPathValues, capfloor_to_trade_mark_cube
from ingot.scenario_pricing.capfloor_market import (Curve, _pydate, _model_clock_view,
    exposure_capfloor_scenario_curves, _bachelier, _source_capfloor_vol_decay,
    _constant_variance_source_vol)
from ingot.scenario_pricing.capfloor_pricing import price_capfloor_paths
from ingot.scenario_pricing.capfloor_exposure import price_exposure_capfloor_paths
