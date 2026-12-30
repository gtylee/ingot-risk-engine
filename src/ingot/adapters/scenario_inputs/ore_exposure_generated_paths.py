"""Bound ORE generated paths and their full factor/source identities."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from ingot.simulation.paths import ScenarioPaths
from ingot.simulation.grid import SimulationGrid
from ingot.scenario_identity import ScenarioIdentity

if TYPE_CHECKING:
    from ingot.ore_definitions import CloseOutGrid
    from .ore_exposure_model import FxSpotBinding


@dataclass(frozen=True, slots=True)
class OreExposureGeneratedPaths:
    """Shared paths plus ORE factor, market-role and numeraire identities."""

    scenarios: ScenarioPaths
    factor_order: tuple[str, ...]
    stream_algorithm: str
    stream_seed: int
    source_sha256: tuple[tuple[str, str], ...]
    market_references: tuple[str, ...]
    model_discount_references: tuple[tuple[str, str], ...]
    scenario_discount_references: tuple[tuple[str, str], ...]
    forward_references: tuple[tuple[str, str], ...]
    fx_spot_bindings: tuple[FxSpotBinding, ...]
    market_role_configurations: tuple[tuple[str, str], ...]
    full_factor_order: tuple[str, ...] | None = None
    closeout_grid: CloseOutGrid | None = None
    equity_log_spots: tuple[tuple[str, np.ndarray], ...] = ()

    def __post_init__(self) -> None:
        full = self.factor_order if self.full_factor_order is None else tuple(self.full_factor_order)
        if full[:len(self.factor_order)] != self.factor_order or len(set(full)) != len(full):
            raise ValueError("full native factor order requires the retained factor prefix")
        object.__setattr__(self, "full_factor_order", full)
        if self.closeout_grid is not None:
            expected_dates = (self.scenarios.identity.clock_reference_date, *tuple(
                day for day in self.closeout_grid.dates
                if day > self.scenarios.identity.clock_reference_date))
            if self.scenarios.grid.calendar_dates != expected_dates:
                raise ValueError("generated ORE paths do not cover their source closeout grid")
        currencies = tuple(self.scenarios.rate_states)
        pairs = tuple(self.scenarios.fx_spots)
        expected = tuple(f"IR:{currency}" for currency in currencies)
        fx_order = tuple(f"FX:{pair.replace('/', '')}" for pair in pairs)
        equities = tuple(name for name, _ in self.equity_log_spots)
        eq_order = tuple(f"EQ:{name}" for name in equities)
        if (len(equities) > 1 or any(not name for name in equities)
                or self.factor_order != expected + fx_order + eq_order
                or not self.stream_algorithm or isinstance(self.stream_seed, bool)
                or self.stream_seed < 0):
            raise ValueError("generated paths differ from the resolved ORE factor or Sobol identity")
        if (tuple(currency for currency, _ in self.model_discount_references) != currencies
                or tuple(currency for currency, _ in self.scenario_discount_references) != currencies
                or tuple(binding.model_pair for binding in self.fx_spot_bindings) != pairs
                or (not self.forward_references and not equities)
                or any(not key or not reference for key, reference in (
                    *self.model_discount_references, *self.scenario_discount_references,
                    *self.forward_references))):
            raise ValueError("generated paths lack ordered selected ORE curve or FX bindings")
        roles = dict(self.market_role_configurations)
        if (len(roles) != len(self.market_role_configurations)
                or not {"lgmcalibration", "fxcalibration", "simulation"}.issubset(roles)
                or any(not value for value in roles.values())):
            raise ValueError("generated paths lack selected ORE market role identities")
        expected_refs = {
            reference for _, reference in (
                *self.model_discount_references, *self.scenario_discount_references,
                *self.forward_references,
            )
        } | {binding.source_reference for binding in self.fx_spot_bindings}
        if set(self.market_references) != expected_refs or len(self.market_references) != len(expected_refs):
            raise ValueError("generated path market references differ from the resolved bindings")
        hashes = tuple(self.source_sha256)
        if (not hashes or len({key for key, _ in hashes}) != len(hashes)
                or any(len(value) != 64 or any(c not in "0123456789abcdef" for c in value)
                       for _, value in hashes)):
            raise ValueError("generated paths require unique source SHA-256 identities")
        eq = []
        shape = len(self.scenarios.grid.calendar_dates), len(self.scenarios.path_ids)
        for name, values in self.equity_log_spots:
            data = np.asarray(values, dtype=np.float64)
            if data.shape != shape or not np.isfinite(data).all():
                raise ValueError("equity scenarios must cover the exact generated date/path grid")
            eq.append((name, np.frombuffer(np.ascontiguousarray(data).tobytes(),
                                           dtype=np.float64).reshape(shape)))
        object.__setattr__(self, "equity_log_spots", tuple(eq))
        object.__setattr__(self, "factor_order", tuple(self.factor_order))
        object.__setattr__(self, "source_sha256", hashes)
        object.__setattr__(self, "market_references", tuple(self.market_references))
        for name in ("model_discount_references", "scenario_discount_references",
                     "forward_references", "fx_spot_bindings", "market_role_configurations"):
            object.__setattr__(self, name, tuple(getattr(self, name)))


@dataclass(frozen=True, slots=True)
class OreExposurePopulation:
    """Metadata-only parent identity for a verified forward-generated population."""
    identity: ScenarioIdentity
    grid: SimulationGrid
    model_spec_fingerprint: str
    stream_seed: int
    source_sha256: tuple[tuple[str, str], ...]
    factor_order: tuple[str, ...]
    full_factor_order: tuple[str, ...]
    closeout_grid: CloseOutGrid | None

    @classmethod
    def from_first_slab(cls, generated: OreExposureGeneratedPaths, samples: int):
        paths = generated.scenarios
        identity = replace(paths.identity, path_ids=tuple(range(samples)))
        result = cls(identity, paths.grid, paths.model_spec_fingerprint,
                     generated.stream_seed, generated.source_sha256, generated.factor_order,
                     generated.full_factor_order, generated.closeout_grid)
        result.require_slab(generated, 0)
        return result

    def require_slab(self, generated: OreExposureGeneratedPaths, start: int) -> int:
        paths = generated.scenarios
        stop = start + len(paths.path_ids)
        ids = self.identity.path_ids[start:stop]
        if (not ids or stop > len(self.identity.path_ids) or paths.path_ids != ids
                or paths.identity != replace(self.identity, path_ids=ids)
                or paths.grid != self.grid or paths.model_spec_fingerprint != self.model_spec_fingerprint
                or generated.stream_seed != self.stream_seed or generated.source_sha256 != self.source_sha256
                or generated.factor_order != self.factor_order or generated.full_factor_order != self.full_factor_order
                or generated.closeout_grid != self.closeout_grid):
            raise ValueError("generated slab does not belong to the complete source population")
        return stop
