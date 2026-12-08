"""Typed source-selected conditional portfolio values, before deflation."""
from __future__ import annotations

from collections.abc import Mapping, Iterator
from dataclasses import dataclass
from datetime import date
from types import MappingProxyType

import numpy as np

from ingot.scenario_identity import ScenarioIdentity


@dataclass(frozen=True, slots=True)
class ExposureLinearPortfolioMarks(Mapping[str, np.ndarray]):
    """Raw marks, resolved contractual maturities and exact scenario identity."""

    values_by_trade: Mapping[str, np.ndarray]
    maturity_by_trade: Mapping[str, date]
    dates: tuple[date, ...]
    identity: ScenarioIdentity
    model_spec_fingerprint: str

    def __post_init__(self):
        values, maturities = dict(self.values_by_trade), dict(self.maturity_by_trade)
        if (not values or set(values) != set(maturities) or not self.dates
                or self.dates[0] != self.identity.clock_reference_date
                or not self.model_spec_fingerprint):
            raise ValueError("portfolio marks need matching date, source and maturity identities")
        shape = (len(self.dates), len(self.identity.path_ids))
        for key, value in values.items():
            arr = np.array(value, dtype=float, copy=True)
            if (not isinstance(maturities[key], date) or arr.shape != shape
                    or not np.isfinite(arr).all()):
                raise ValueError("portfolio marks require finite [date,path] arrays and maturity")
            arr.setflags(write=False)
            values[key] = arr
        object.__setattr__(self, "values_by_trade", MappingProxyType(values))
        object.__setattr__(self, "maturity_by_trade", MappingProxyType(maturities))

    def __getitem__(self, key: str) -> np.ndarray:
        return self.values_by_trade[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.values_by_trade)

    def __len__(self) -> int:
        return len(self.values_by_trade)
