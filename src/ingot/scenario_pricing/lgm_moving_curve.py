"""Moving-tenor conditional curves for ORE ScenarioSimMarket paths."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from datetime import date
from dataclasses import dataclass
from math import isfinite
from typing import Mapping, Protocol

import numpy as np
import QuantLib as ql

from ingot.market_builders.scenario_curve_grid import (
    MovingDiscountGeometry, PreparedMovingDiscounts, ScenarioCurveGrid,
)
from ingot.simulation.cross_asset_lgm import CrossAssetLgmSpec
from ingot.simulation.lgm import LGM1F
from ingot.simulation.paths import ScenarioPaths
from ingot.simulation.grid import SimulationGrid


# Bound the path-dependent arrays by actual storage, not a fixed row count.
# At small path counts the entire useful portfolio grid can stay resident;
# at large path counts evict LRU rows without growing with path count.
_NODE_CACHE_MAX_BYTES = 64 * 1024 * 1024
_RECIPE_CACHE_CAPACITY = 16384


class _CurveBinding(Protocol):
    currency: str
    reference: str
    curve: object


@dataclass(frozen=True, slots=True)
class MovingLgmSourceGeometry:
    """Path-free binding/cache handle; never retains another slab's nodes."""
    spec: CrossAssetLgmSpec
    grid: ScenarioCurveGrid | None
    path_grid: SimulationGrid
    model_spec_fingerprint: str
    discount_curves: Mapping[str, _CurveBinding]
    projection_curves: Mapping[str, _CurveBinding]
    conditional_discount_curves: Mapping[str, object]
    conditional_projection_curves: Mapping[str, object]
    tenor_dates: dict
    interpolation_geometry: dict
    recipes: OrderedDict


class MovingLgmCurveGrid:
    """Resolve and interpolate pathwise curves from scenario-date tenor nodes.

    ORE moves discount curves with the numeric DateGrid time and index curves
    by date. It calculates tenor times with the domestic simulation curve
    clock, applies its positive discount floor, then ScenarioSimMarket rebuilds
    each path curve with the selected target curve's own day counter.
    """

    def __init__(
        self,
        paths: ScenarioPaths,
        spec: CrossAssetLgmSpec,
        discount_curves: Mapping[str, _CurveBinding],
        projection_curves: Mapping[str, _CurveBinding],
        conditional_discount_curves: Mapping[str, object],
        conditional_projection_curves: Mapping[str, object],
        grid: ScenarioCurveGrid | None,
    ) -> None:
        self.paths = paths
        self.spec = spec
        self.discount_curves = discount_curves
        self.projection_curves = projection_curves
        self.conditional_discount_curves = conditional_discount_curves
        self.conditional_projection_curves = conditional_projection_curves
        self.grid = grid
        self._cache: OrderedDict[tuple[str, int, int, bool], tuple[np.ndarray, PreparedMovingDiscounts]] = OrderedDict()
        # Deterministic tenor dates are shared across currency/curve roles;
        # geometry is separate per source curve because its clock may differ.
        self._tenor_dates: dict[int, tuple[date, ...]] = {}
        self._interpolation_geometry: dict[int, MovingDiscountGeometry] = {}
        self._cache_bytes = 0
        self._sequential = False
        # Coefficients depend on curve/role, exact row and model, not paths.
        # Keep them even if a larger path vector must be evicted.
        self._recipes: OrderedDict[tuple[str, int, int, bool], bytes] = OrderedDict()

    @contextmanager
    def sequential_node_reads(self):
        """Finish a slab with adjacent node reuse, retaining source recipes only."""
        previous = self._sequential
        self._cache.clear()
        self._cache_bytes = 0
        self._sequential = True
        try:
            yield
        finally:
            self._cache.clear()
            self._cache_bytes = 0
            self._sequential = previous

    def source_geometry(self) -> MovingLgmSourceGeometry:
        """Export only immutable binding identities and path-independent recipes."""
        return MovingLgmSourceGeometry(
            self.spec, self.grid, self.paths.grid, self.paths.model_spec_fingerprint,
            self.discount_curves, self.projection_curves, self.conditional_discount_curves,
            self.conditional_projection_curves, self._tenor_dates,
            self._interpolation_geometry, self._recipes)

    def reuse_source_geometry(self, parent: MovingLgmCurveGrid | MovingLgmSourceGeometry) -> None:
        """Share only path-independent recipes bound to exact source identities.

        Path-node arrays and row bond caches remain independent. A detached
        handle allows a forward producer to release each slab before advancing.
        """
        geometry = parent.source_geometry() if isinstance(parent, MovingLgmCurveGrid) else parent
        if (not isinstance(geometry, MovingLgmSourceGeometry)
                or self.spec is not geometry.spec or self.grid is not geometry.grid
                or self.paths.grid != geometry.path_grid
                or self.paths.model_spec_fingerprint != geometry.model_spec_fingerprint
                or any(tuple(left) != tuple(right)
                       or any(left[key] is not right[key] for key in left)
                       for left, right in ((self.discount_curves, geometry.discount_curves),
                                           (self.projection_curves, geometry.projection_curves),
                                           (self.conditional_discount_curves, geometry.conditional_discount_curves),
                                           (self.conditional_projection_curves, geometry.conditional_projection_curves)))):
            raise ValueError("moving-curve slice requires the exact source market geometry")
        self._tenor_dates = geometry.tenor_dates
        self._interpolation_geometry = geometry.interpolation_geometry
        self._recipes = geometry.recipes

    def _binding(self, currency: str, curve: object | None) -> _CurveBinding:
        code = currency.upper()
        if curve is None:
            return self.discount_curves[code]
        for key, binding in self.discount_curves.items():
            if binding.currency == code and curve is self.conditional_discount_curves.get(key):
                return binding
        for key, binding in self.projection_curves.items():
            if binding.currency == code and curve is self.conditional_projection_curves.get(key):
                return binding
        discount = self.discount_curves[code]
        projections = [binding for binding in self.projection_curves.values()
                       if binding.currency == code and curve is binding.curve]
        if curve is discount.curve:
            if projections:
                raise ValueError("shared source curve requires an explicit conditional role view")
            return discount
        if projections:
            return projections[0]
        raise ValueError(f"curve is not a selected ScenarioSimMarket role for {code}")

    @staticmethod
    def _source_discount(term_structure: object, time: float) -> float:
        # Native implied curves pass numeric relative time into the target
        # term structure, even if its own date clock differs from the model.
        value = term_structure.discount(time, term_structure.allowsExtrapolation())
        result = float(value)
        if not isfinite(result) or result <= 0.0:
            raise ValueError("conditional bond source discounts must be finite and positive")
        return result

    def _node_recipe(self, binding: _CurveBinding, row: int, scenario_date: date,
                     scenario_time: float, projection: bool) -> tuple[tuple[float, float, float], ...]:
        """Prepare source-clock scalar coefficients independent of path count."""
        grid = self.grid
        if grid is None:
            raise ValueError("moving curve nodes require a configured scenario grid")
        model_curves = dict(self.spec.rate_curves)
        source = binding.curve if projection else model_curves[binding.currency]
        source_term = getattr(source, "term_structure", None)
        if source_term is None:
            raise ValueError(f"selected curve lacks its source term structure: {binding.reference}")
        domestic = model_curves[self.spec.domestic_currency]
        domestic_term = getattr(domestic, "term_structure", None)
        if domestic_term is None:
            raise ValueError("selected domestic simulation curve lacks its QuantLib day counter")
        generator_clock = domestic_term.dayCounter()
        q_scenario = ql.Date(scenario_date.day, scenario_date.month, scenario_date.year)
        q_asof = ql.Date(
            self.paths.identity.clock_reference_date.day,
            self.paths.identity.clock_reference_date.month,
            self.paths.identity.clock_reference_date.year,
        )
        curve_time = scenario_time
        if projection:
            curve_time = float(generator_clock.yearFraction(q_asof, q_scenario))

        model = LGM1F(dict(self.spec.rate_params)[binding.currency])
        p0_t = self._source_discount(source_term, curve_time)
        h_t, zeta_t = model.H(curve_time), model.zeta(curve_time)
        tenor_dates = self._tenor_dates.get(row)
        if tenor_dates is None:
            tenor_dates = grid.node_dates(scenario_date)
            self._tenor_dates[row] = tenor_dates
        terms = []
        for maturity_date in tenor_dates[1:]:
            q_maturity = ql.Date(
                maturity_date.day, maturity_date.month, maturity_date.year)
            maturity = curve_time + generator_clock.yearFraction(q_scenario, q_maturity)
            p0_maturity = self._source_discount(source_term, maturity)
            h_maturity = model.H(maturity)
            terms.append((p0_maturity / p0_t, h_maturity - h_t,
                          0.5 * (h_maturity**2 - h_t**2) * zeta_t))
        return tuple(terms)

    def _node_coefficients(self, binding: _CurveBinding, row: int, scenario_date: date,
                           scenario_time: float, projection: bool) -> np.ndarray:
        """Shared NumPy and Torch view of the same source-clock recipe."""
        key = (binding.currency, id(binding.curve), row, projection)
        recipe = self._recipes.get(key)
        if recipe is None:
            terms = self._node_recipe(binding, row, scenario_date, scenario_time, projection)
            # This geometry is shared by exact sibling slabs. Pack coefficients
            # once into immutable contiguous rows, retaining no scenario state.
            recipe = np.asarray(terms, dtype=float).T.tobytes()
            self._recipes[key] = recipe
            if len(self._recipes) > _RECIPE_CACHE_CAPACITY:
                self._recipes.popitem(last=False)
        else:
            self._recipes.move_to_end(key)
        return np.frombuffer(recipe, dtype=float).reshape(3, -1)

    def _nodes(self, binding: _CurveBinding, row: int, scenario_date: date,
               scenario_time: float) -> tuple[np.ndarray, PreparedMovingDiscounts]:
        grid = self.grid
        if grid is None:
            raise ValueError("moving curve nodes require a configured scenario grid")
        projection = any(binding is candidate for candidate in self.projection_curves.values())
        key = (binding.currency, id(binding.curve), row, projection)
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached
        state = self.paths.rate_states[binding.currency][row]
        # Evaluate the same expression in contiguous path rows. No
        # reduction over paths or tenors, and no path data in the recipe.
        ratio, delta, drift = self._node_coefficients(
            binding, row, scenario_date, scenario_time, projection)
        nodes = np.empty((1 + len(ratio), len(state)), dtype=float)
        nodes[0] = 1.0
        body = nodes[1:]
        np.multiply(-delta[:, None], state, out=body)
        body -= drift[:, None]
        np.exp(body, out=body)
        body *= ratio[:, None]
        # Preserve contiguous path columns for interpolation. The floor
        # validates input and geometry.prepare checks the resulting discounts.
        values = grid.apply_moving_discount_floor(nodes.T)
        # The interpolation clock is the target curve's own day counter,
        # not the generator clock used to create its moving node quotes.
        curve_key = id(binding.curve)
        geometry = self._interpolation_geometry.get(curve_key)
        if geometry is None:
            target = getattr(binding.curve, "term_structure", None)
            if target is None:
                raise ValueError(f"selected curve lacks its source term structure: {binding.reference}")
            geometry = grid.moving_geometry(self.paths.identity.clock_reference_date,
                                            target.dayCounter())
            self._interpolation_geometry[curve_key] = geometry
        entry = values, geometry.prepare(values)
        entry_bytes = values.nbytes + entry[1].log_discounts.nbytes
        if entry_bytes <= _NODE_CACHE_MAX_BYTES:
            while self._cache and (self._sequential or
                                   self._cache_bytes + entry_bytes > _NODE_CACHE_MAX_BYTES):
                _, (old_values, old_prepared) = self._cache.popitem(last=False)
                self._cache_bytes -= old_values.nbytes + old_prepared.log_discounts.nbytes
            self._cache[key] = entry
            self._cache_bytes += entry_bytes
        return entry

    def nodes(self, currency: str, row: int, valuation_date: date, time: float,
              *, curve: object | None = None) -> np.ndarray:
        if self.grid is None:
            raise ValueError("scenario-date curve nodes require a configured ScenarioSimMarket grid")
        binding = self._binding(currency, curve)
        # Diagnostics must not expose the owning cached array: a caller can
        # re-enable writes on an owning readonly NumPy array. A detached copy
        # keeps cached nodes and prepared logarithms coherent without adding
        # a copy to the conditional-discount hot path.
        result = self._nodes(binding, row, valuation_date, time)[0].copy()
        result.setflags(write=False)
        return result

    def discount(self, currency: str, row: int, time: float,
                 valuation_date: date, maturity_date: date,
                 *, curve: object | None = None,
                 scenario_date: date | None = None,
                 scenario_time: float | None = None) -> np.ndarray:
        grid = self.grid
        if grid is None:
            raise ValueError("moving curve interpolation requires a configured scenario grid")
        binding = self._binding(currency, curve)
        source = getattr(binding.curve, "term_structure", None)
        if source is None:
            raise ValueError(f"selected curve lacks its source term structure: {binding.reference}")
        node_date = valuation_date if scenario_date is None else scenario_date
        node_time = time if scenario_time is None else scenario_time
        _, prepared = self._nodes(binding, row, node_date, node_time)
        return prepared.discount(valuation_date, maturity_date,
                                 allow_extrapolation=bool(source.allowsExtrapolation()))


__all__ = ["MovingLgmCurveGrid"]
