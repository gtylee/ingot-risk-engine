"""Moving-tenor conditional curves for ORE ScenarioSimMarket paths."""
from __future__ import annotations

from collections import OrderedDict
from datetime import date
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


_CACHE_CAPACITY = 128


class _CurveBinding(Protocol):
    currency: str
    reference: str
    curve: object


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

    def _nodes(self, binding: _CurveBinding, row: int, valuation_date: date,
               time: float) -> tuple[np.ndarray, PreparedMovingDiscounts]:
        grid = self.grid
        if grid is None:
            raise ValueError("moving curve nodes require a configured scenario grid")
        projection = any(binding is candidate for candidate in self.projection_curves.values())
        key = (binding.currency, id(binding.curve), row, projection)
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached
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
        q_valuation = ql.Date(valuation_date.day, valuation_date.month, valuation_date.year)
        q_asof = ql.Date(
            self.paths.identity.clock_reference_date.day,
            self.paths.identity.clock_reference_date.month,
            self.paths.identity.clock_reference_date.year,
        )
        curve_time = time
        if projection:
            curve_time = float(generator_clock.yearFraction(q_asof, q_valuation))

        model = LGM1F(dict(self.spec.rate_params)[binding.currency])
        state = self.paths.rate_states[binding.currency][row]
        p0_t = self._source_discount(source_term, curve_time)
        h_t, zeta_t = model.H(curve_time), model.zeta(curve_time)
        nodes = [np.ones(len(self.paths.path_ids), dtype=float)]
        tenor_dates = self._tenor_dates.get(row)
        if tenor_dates is None:
            tenor_dates = grid.node_dates(valuation_date)
            self._tenor_dates[row] = tenor_dates
        for maturity_date in tenor_dates[1:]:
            q_maturity = ql.Date(
                maturity_date.day, maturity_date.month, maturity_date.year)
            maturity = curve_time + generator_clock.yearFraction(q_valuation, q_maturity)
            p0_maturity = self._source_discount(source_term, maturity)
            h_maturity = model.H(maturity)
            nodes.append(np.asarray(
                (p0_maturity / p0_t)
                * np.exp(-(h_maturity - h_t) * state
                         - 0.5 * (h_maturity**2 - h_t**2) * zeta_t),
                dtype=float,
            ))
        values = grid.apply_moving_discount_floor(np.column_stack(nodes))
        if not np.isfinite(values).all() or np.any(values <= 0.0):
            raise ValueError(f"moving scenario curve has invalid tenor discounts: {binding.reference}")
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
        self._cache[key] = entry
        self._cache.move_to_end(key)
        if len(self._cache) > _CACHE_CAPACITY:
            self._cache.popitem(last=False)
        return entry

    def nodes(self, currency: str, row: int, valuation_date: date, time: float,
              *, curve: object | None = None) -> np.ndarray:
        if self.grid is None:
            raise ValueError("scenario-date curve nodes require a configured ScenarioSimMarket grid")
        binding = self._binding(currency, curve)
        return self._nodes(binding, row, valuation_date, time)[0]

    def discount(self, currency: str, row: int, time: float,
                 valuation_date: date, maturity_date: date,
                 *, curve: object | None = None) -> np.ndarray:
        grid = self.grid
        if grid is None:
            raise ValueError("moving curve interpolation requires a configured scenario grid")
        binding = self._binding(currency, curve)
        source = getattr(binding.curve, "term_structure", None)
        if source is None:
            raise ValueError(f"selected curve lacks its source term structure: {binding.reference}")
        _, prepared = self._nodes(binding, row, valuation_date, time)
        return prepared.discount(valuation_date, maturity_date,
                                 allow_extrapolation=bool(source.allowsExtrapolation()))


__all__ = ["MovingLgmCurveGrid"]
