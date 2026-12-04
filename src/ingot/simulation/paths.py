"""Validated scenario output arrays and run/grid identity."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ingot.scenario_identity import ScenarioIdentity
from .grid import SimulationGrid


@dataclass(frozen=True, slots=True)
class ScenarioPaths:
    """Factor outputs; each state and numeraire is in ``[date, path]`` order.

    This object is not a set of scenario discount or forwarding curves. The
    carried identity binds arrays to currencies, measure, clock and path order.
    """
    rate_states: Mapping[str, np.ndarray]
    fx_spots: Mapping[str, np.ndarray]
    numeraires: Mapping[str, np.ndarray]
    grid: SimulationGrid
    path_ids: tuple[int, ...]
    base_currency: str
    measure_currency: str
    measure: str
    identity: ScenarioIdentity
    model_fingerprints: Mapping[str, str]
    model_spec_fingerprint: str
    curve_fingerprints: Mapping[str, str]
    grid_fingerprint: str

    def __post_init__(self):
        paths = tuple(self.path_ids)
        if paths != self.identity.path_ids or not paths:
            raise ValueError("scenario path IDs must exactly match scenario identity")
        if (self.identity.base_currency != self.base_currency.upper()
                or self.identity.measure_currency != self.measure_currency.upper()
                or self.identity.measure != self.measure
                or self.identity.clock_reference_date != self.grid.calendar_dates[0]
                or self.identity.day_counter != self.grid.model_clock):
            raise ValueError("scenario identity metadata must match paths and grid")
        expected_grid = _grid_fingerprint(self.grid)
        if self.grid_fingerprint != expected_grid:
            raise ValueError("scenario grid differs from the grid used to generate these paths")
        ndate, npath = len(self.grid.calendar_dates), len(paths)
        rates = {str(k).upper(): _validated_path_array(v, (ndate, npath), f"rate_states[{k}]")
                 for k, v in self.rate_states.items()}
        fx = {str(k).upper(): _validated_path_array(v, (ndate, npath), f"fx_spots[{k}]", positive=True)
              for k, v in self.fx_spots.items()}
        nums = {str(k).upper(): _validated_path_array(v, (ndate, npath), f"numeraires[{k}]", positive=True)
                for k, v in self.numeraires.items()}
        if set(rates) != set(self.model_fingerprints) or set(rates) != set(nums):
            raise ValueError("scenario model fingerprints, rates, and numeraires must cover the same currencies")
        if not rates or any(not isinstance(v, str) or not v for v in self.model_fingerprints.values()):
            raise ValueError("scenario model parameter fingerprints must be non-empty")
        if not isinstance(self.model_spec_fingerprint, str) or not self.model_spec_fingerprint:
            raise ValueError("scenario model specification fingerprint must be non-empty")
        if not self.curve_fingerprints or any(not isinstance(v, str) or not v for v in self.curve_fingerprints.values()):
            raise ValueError("scenario curve fingerprints must be non-empty")
        if not set(rates).issubset(self.curve_fingerprints):
            raise ValueError("scenario curves must cover each simulated rate currency")
        for currency, values in nums.items():
            if not np.allclose(values[0], 1.0, rtol=0.0, atol=1e-12):
                raise ValueError(f"{currency} numeraire must be normalized to N(0)=1")
        object.__setattr__(self, "rate_states", MappingProxyType(rates))
        object.__setattr__(self, "fx_spots", MappingProxyType(fx))
        object.__setattr__(self, "numeraires", MappingProxyType(nums))
        object.__setattr__(self, "path_ids", paths)
        object.__setattr__(self, "base_currency", self.base_currency.upper())
        object.__setattr__(self, "measure_currency", self.measure_currency.upper())
        object.__setattr__(self, "model_fingerprints", MappingProxyType(dict(self.model_fingerprints)))
        object.__setattr__(self, "curve_fingerprints", MappingProxyType(dict(self.curve_fingerprints)))


def _validated_path_array(value, shape, name, *, positive=False):
    result = np.array(value, dtype=float, copy=True)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite [date, path] array with shape {shape}")
    if positive and np.any(result <= 0):
        raise ValueError(f"{name} must contain positive values")
    result.setflags(write=False)
    return result


def _grid_fingerprint(grid: SimulationGrid) -> str:
    payload = repr((grid.model_clock, tuple(grid.calendar_dates), tuple(grid.model_times)))
    return sha256(payload.encode("utf-8")).hexdigest()
