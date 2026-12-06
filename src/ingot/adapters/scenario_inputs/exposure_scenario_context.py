"""Immutable inputs for a source-selected Exposure path valuation."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite
from numbers import Real
from types import MappingProxyType
from typing import Generic, Mapping, TypeVar

from ingot.scenario_identity import ScenarioIdentity
from ingot.simulation.domestic_paths import DomesticGaussianPaths
from ingot.simulation.multicurrency import MultiCcyLgmParams

MarketT = TypeVar("MarketT")
FixingKey = date | tuple[str, date]


@dataclass(frozen=True, slots=True)
class ExposureScenarioContext(Generic[MarketT]):
    """Bind one typed market to its clock, model, paths and fixing history."""

    market: MarketT
    paths: DomesticGaussianPaths
    models: MultiCcyLgmParams
    historical_fixings: Mapping[FixingKey, float] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.paths, DomesticGaussianPaths):
            raise TypeError("typed domestic scenario paths are required")
        if not isinstance(self.models, MultiCcyLgmParams):
            raise TypeError("explicit multicurrency model parameters are required")
        identity: ScenarioIdentity = self.paths.identity
        market_asof = getattr(self.market, "asof", None)
        if (isinstance(market_asof, datetime) or not isinstance(market_asof, date)
                or market_asof != identity.clock_reference_date
                or self.paths.grid.calendar_dates[0] != identity.clock_reference_date
                or self.paths.grid.model_clock != identity.day_counter):
            raise ValueError("scenario context clock differs from selected market and paths")
        if self.historical_fixings is not None:
            fixings = {}
            for key, value in self.historical_fixings.items():
                fixing_date = key if isinstance(key, date) else (
                    key[1] if isinstance(key, tuple) and len(key) == 2
                    and isinstance(key[0], str) and key[0] else None)
                if (isinstance(fixing_date, datetime) or not isinstance(fixing_date, date)
                        or isinstance(value, bool) or not isinstance(value, Real)
                        or not isfinite(float(value))):
                    raise ValueError("scenario context fixings require typed keys and finite numeric values")
                fixings[key] = float(value)
            object.__setattr__(self, "historical_fixings", MappingProxyType(fixings))
