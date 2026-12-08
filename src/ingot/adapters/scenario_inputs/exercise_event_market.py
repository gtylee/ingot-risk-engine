"""Independent enriched-event domestic LGM paths from calibrated ORE market.

This is a source-calibrated diagnostic, not the native Sobol coordinate run.
The original observation dates and numerical times are preserved; additional
contractually relevant dates only enrich the independent simulation grid.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from typing import Iterable

import numpy as np
import QuantLib as ql

from ingot.adapters.scenario_inputs.ore_exposure_paths import _GridCurveView
from ingot.curve_views import curve_fingerprint
from ingot.ore_definitions._grid import _day_counter
from ingot.scenario_identity import ScenarioIdentity
from ingot.scenario_pricing.lgm_market import LgmCurveBinding, LgmScenarioMarket
from ingot.simulation.cross_asset_lgm import CrossAssetLgmSpec
from ingot.simulation.grid import SimulationGrid
from ingot.simulation.lgm import LGM1F, parameter_fingerprint
from ingot.simulation.paths import ScenarioPaths, _grid_fingerprint
from ingot.simulation.random_streams import RandomStreamSpec


@dataclass(frozen=True)
class _EventGrid:
    asof: date
    grid: SimulationGrid


def enriched_grid(source: LgmScenarioMarket, events: Iterable[date]) -> SimulationGrid:
    original = source.paths.grid
    asof = original.calendar_dates[0]
    dates = tuple(sorted(set(original.calendar_dates) | {day for day in events if day > asof}))
    clock = _day_counter(original.model_clock)
    q_asof = ql.Date(asof.day, asof.month, asof.year)
    original_times = dict(zip(original.calendar_dates, original.model_times))
    times = tuple(original_times[day] if day in original_times else float(clock.yearFraction(
        q_asof, ql.Date(day.day, day.month, day.year))) for day in dates)
    return SimulationGrid(dates, times, original.model_clock)


def independent_exercise_market(source: LgmScenarioMarket, grid: SimulationGrid, *,
                                seed: int, count: int) -> LgmScenarioMarket:
    """Simulate the calibrated domestic rate marginal on enriched event dates."""
    if type(count) is not int or count <= 0:
        raise ValueError("exercise path count must be a positive integer")
    ccy = source.measure_currency
    if grid.calendar_dates[0] != source.paths.grid.calendar_dates[0] or grid.model_clock != source.process_clock:
        raise ValueError("exercise grid must retain the selected model reference and clock")
    if any(day not in grid.calendar_dates or grid.model_times[grid.calendar_dates.index(day)] != t
           for day, t in zip(source.paths.grid.calendar_dates, source.paths.grid.model_times)):
        raise ValueError("exercise grid must retain all original observation dates/times")
    asof = grid.calendar_dates[0]
    event_source = _EventGrid(asof, grid)
    params = dict(source.spec.rate_params)[ccy]
    recipe = source.conditional_curve_grid
    if recipe is None:
        raise ValueError("exercise source market requires explicit ScenarioSimMarket curve recipe")

    def rebuild(binding):
        view = binding.curve
        return LgmCurveBinding(ccy, binding.reference, _GridCurveView(
            binding.reference, view.term_structure, event_source, view.provenance,
            model_day_counter=view.day_counter))

    discount = rebuild(source.discount_curves[ccy])
    projections = {index: rebuild(binding) for index, binding in source.projection_curves.items()
                   if binding.currency == ccy}
    if not projections:
        raise ValueError("exercise source has no same-currency named projection curve")
    selected_model_curve = dict(source.spec.rate_curves)[ccy]
    model_curve = _GridCurveView(discount.reference, selected_model_curve.term_structure,
        event_source, selected_model_curve.provenance, model_day_counter=params.model_day_counter)
    model = LGM1F(params)
    variances = np.diff([model.zeta(time) for time in grid.model_times])
    if np.any(variances < 0):
        raise ValueError("source domestic LGM variance clock is not increasing")
    stream = RandomStreamSpec(seed, len(variances), (f"IR:{ccy}",), tuple(range(count)))
    draws = stream.draws()[:, 0, :]
    states = np.vstack((np.zeros(count), np.cumsum(np.sqrt(variances)[:, None] * draws, axis=0)))
    numeraires = np.vstack([model.numeraire(t, states[row], model_curve)
                            for row, t in enumerate(grid.model_times)])
    ids = tuple(range(count))
    fingerprints = {ccy: curve_fingerprint(model_curve, grid.calendar_dates, grid.model_times)}
    for b in (discount, *projections.values()):
        fingerprints[b.reference] = curve_fingerprint(b.curve, grid.calendar_dates, grid.model_times)

    def sample(binding):
        curve = _GridCurveView(binding.reference, recipe.sample(binding.curve.term_structure, asof),
            event_source, binding.curve.provenance, model_day_counter=params.model_day_counter)
        curve.source_curve_fingerprint = fingerprints[binding.reference]
        curve.scenario_curve_grid_sha256 = recipe.digest
        return curve

    spec = CrossAssetLgmSpec(ccy, (ccy,), ((ccy, params),), ((ccy, model_curve),),
                             (), ((1.0,),), "LGM", grid.model_clock)
    spec_digest = sha256(repr((source.paths.model_spec_fingerprint, parameter_fingerprint(params),
        tuple(sorted(fingerprints.items())), _grid_fingerprint(grid), recipe.digest,
        "independent-domestic-conditional-exercise")).encode()).hexdigest()
    identity = ScenarioIdentity(f"exercise-pcg64:{spec_digest[:16]}:{seed}:{count}", ccy, ccy,
                                "LGM", asof, grid.model_clock, ids)
    paths = ScenarioPaths({ccy: states}, {}, {ccy: numeraires}, grid, ids, ccy, ccy, "LGM", identity,
        {ccy: parameter_fingerprint(params)}, spec_digest, fingerprints, _grid_fingerprint(grid))
    return LgmScenarioMarket(paths, spec, {ccy: discount}, projections,
        {ccy: sample(discount)}, {index: sample(binding) for index, binding in projections.items()}, recipe)
