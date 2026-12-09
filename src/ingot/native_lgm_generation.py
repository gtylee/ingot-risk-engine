"""Ephemeral native source plan: validate bindings before generating random paths.

Only the resulting immutable ScenarioPaths may enter a retained generation.
The curve views and conditional market are working state, not cache artifacts.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ingot.scenario_identity import ScenarioIdentity
from ingot.scenario_pricing.lgm_market import LgmCurveBinding, LgmScenarioMarket
from ingot.simulation.cross_asset_lgm import CrossAssetLgmSpec
from ingot.simulation.cross_asset_paths import simulate_cross_asset_paths
from ingot.simulation.grid import SimulationGrid
from ingot.simulation.lgm import LGM1F
from ingot.simulation.paths import ScenarioPaths, _grid_fingerprint
from ingot.simulation.sobol_bridge import SobolBridgeStream


@dataclass(frozen=True, slots=True)
class PreparedNativeLgmMarket:
    """Source-derived exact event/role plan shared by cold and incremental pricing."""

    spec: CrossAssetLgmSpec
    grid: SimulationGrid
    stream: SobolBridgeStream
    initial_fx_spots: Mapping[str, float]
    paths_identity: ScenarioIdentity
    model_spec_fingerprint: str
    model_fingerprints: Mapping[str, str]
    curve_fingerprints: Mapping[str, str]
    index_convention_identity: str
    discount_curves: Mapping[str, LgmCurveBinding]
    projection_curves: Mapping[str, LgmCurveBinding]
    additional_yield_curves: Mapping[str, LgmCurveBinding]

    def __post_init__(self):
        for name in ("initial_fx_spots", "model_fingerprints", "curve_fingerprints",
                     "discount_curves", "projection_curves", "additional_yield_curves"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))

    def matches_paths(self, paths: ScenarioPaths) -> bool:
        """Check full native identity, not merely a matching Sobol seed or path count."""
        return (type(paths) is ScenarioPaths
                and paths.identity == self.paths_identity
                and paths.grid == self.grid
                and paths.grid_fingerprint == _grid_fingerprint(self.grid)
                and paths.path_ids == self.stream.path_ids
                and paths.model_spec_fingerprint == self.model_spec_fingerprint
                and paths.model_fingerprints == self.model_fingerprints
                and paths.curve_fingerprints == self.curve_fingerprints
                and paths.index_convention_identity == self.index_convention_identity)

    def bind_paths(self, paths: ScenarioPaths) -> LgmScenarioMarket:
        """Recreate a disposable pricing market against compatible retained immutable paths."""
        if not self.matches_paths(paths):
            raise ValueError("native LGM source plan differs from supplied exact paths")
        return LgmScenarioMarket(paths, self.spec, self.discount_curves,
            self.projection_curves, additional_yield_curves=self.additional_yield_curves)

    def generate(self):
        """The single ordinary exact simulator, retaining historical array identities."""
        spec, grid, stream = self.spec, self.grid, self.stream
        currencies, ccy = spec.currencies, spec.domestic_currency
        samples = simulate_cross_asset_paths(spec, grid, stream, len(stream.path_ids),
            initial_rate_states={code:0.0 for code in currencies},
            initial_fx_spots=self.initial_fx_spots)
        states = {code:samples.rate(code) for code in currencies}
        models = {code:LGM1F(p) for code,p in spec.rate_params}
        numeraires = {code:np.vstack([
            models[code].numeraire(t, states[code][i], self.discount_curves[code].curve)
            for i,t in enumerate(grid.model_times)]) for code in currencies}
        fx = {factor.pair:np.exp(samples.fx_log_spot(factor.pair)) for factor in spec.fx_factors}
        paths = ScenarioPaths(states, fx, numeraires, grid, stream.path_ids,
            ccy, ccy, "LGM", self.paths_identity, self.model_fingerprints,
            self.model_spec_fingerprint, self.curve_fingerprints, _grid_fingerprint(grid),
            index_convention_identity=self.index_convention_identity)
        return self.bind_paths(paths), samples
