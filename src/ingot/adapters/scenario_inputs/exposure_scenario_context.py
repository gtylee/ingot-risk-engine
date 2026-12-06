"""Immutable inputs for a source-selected Exposure path valuation."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite
from numbers import Real
from types import MappingProxyType
from typing import Mapping

from ingot.adapters.scenario_inputs.exposure_path_market import ExposurePathMarket
from ingot.scenario_identity import ScenarioIdentity
from ingot.simulation.domestic_paths import DomesticGaussianPaths
from ingot.simulation.multicurrency import MultiCcyLgmParams, model_spec_fingerprint


@dataclass(frozen=True, slots=True)
class ExposureScenarioContext:
    """Bind selected market roles, valuation clock, path identity and fixings."""

    market: ExposurePathMarket
    paths: DomesticGaussianPaths
    models: MultiCcyLgmParams
    historical_fixings: Mapping[date, float] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.market, ExposurePathMarket):
            raise TypeError("source-selected Exposure market is required")
        if not isinstance(self.paths, DomesticGaussianPaths):
            raise TypeError("typed domestic scenario paths are required")
        if not isinstance(self.models, MultiCcyLgmParams):
            raise TypeError("explicit multicurrency model parameters are required")
        identity: ScenarioIdentity = self.paths.identity
        if (self.market.assembly.asof != identity.clock_reference_date
                or self.paths.grid.calendar_dates[0] != identity.clock_reference_date
                or self.paths.grid.model_clock != identity.day_counter
                or self.paths.model_spec_fingerprint != model_spec_fingerprint(self.models)):
            raise ValueError("scenario context clock or model differs from selected market and paths")
        if self.historical_fixings is not None:
            fixings = {}
            for day, value in self.historical_fixings.items():
                if (isinstance(day, datetime) or not isinstance(day, date)
                        or isinstance(value, bool) or not isinstance(value, Real)
                        or not isfinite(float(value))):
                    raise ValueError("scenario context fixings require finite dated numeric values")
                fixings[day] = float(value)
            object.__setattr__(self, "historical_fixings", MappingProxyType(fixings))
