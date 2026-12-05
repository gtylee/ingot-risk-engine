"""Exact joint-Gaussian domestic-measure IR/FX path sampler."""
from __future__ import annotations

from math import isfinite, log
from typing import Mapping

import numpy as np

from ingot.curve_views import curve_fingerprint
from ingot.scenario_identity import ScenarioIdentity, canonical_day_counter
from .domestic_paths import DOMESTIC_BANK_ACCOUNT, DomesticGaussianPaths
from .domestic_transition import DomesticGaussianSpec, domestic_transition
from .grid import SimulationGrid
from .lgm import DiscountCurve, LGM1F, parameter_fingerprint
from .multicurrency import MultiCcyLgmParams, model_spec_fingerprint
from .random_streams import RandomStreamSpec


DOMESTIC_FACTOR_ORDER = ("domestic_rate", "foreign_rate", "domestic_account",
                         "foreign_account", "fx")


def simulate_domestic(params: MultiCcyLgmParams, curves: Mapping[str, DiscountCurve],
                      spot: float, grid: SimulationGrid, stream: RandomStreamSpec,
                      domestic_currency: str, foreign_currency: str, *,
                      run_id: str) -> DomesticGaussianPaths:
    """Sample the five-coordinate kernel; spot is domestic units per foreign unit."""
    domestic, foreign = domestic_currency.upper(), foreign_currency.upper()
    pair = f"{foreign}/{domestic}"
    if (domestic == foreign or len(domestic) != 3 or len(foreign) != 3
            or set(params.ir_params) != {domestic, foreign}
            or set(params.fx_vols) != {pair} or set(curves) != {domestic, foreign}):
        raise ValueError("one explicitly oriented foreign/domestic FX pair is required")
    if not isfinite(spot) or spot <= 0:
        raise ValueError("initial FX spot must be positive and finite")
    if not run_id or not run_id.strip():
        raise ValueError("a stable run ID is required")
    if stream.steps != len(grid.model_times)-1 or stream.factor_order != DOMESTIC_FACTOR_ORDER:
        raise ValueError("stream steps and five-factor draw order must match the grid")
    if any(p.model_reference_date is not None and p.model_reference_date != grid.calendar_dates[0]
           or p.model_day_counter is not None and p.model_day_counter != grid.model_clock
           for p in params.ir_params.values()):
        raise ValueError("model clock differs from scenario grid")
    if any(canonical_day_counter(curves[c].day_counter) != grid.model_clock
           for c in (domestic, foreign)):
        raise ValueError("curve clock differs from scenario grid")
    fingerprints = tuple(curve_fingerprint(curves[c], grid.calendar_dates, grid.model_times)
                         for c in (domestic, foreign))
    for c in (domestic, foreign):
        p = params.ir_params[c]
        if p.provenance.startswith("calibrated-lgm:v1;"):
            fields = dict(part.split("=", 1) for part in p.provenance.split(";")[1:] if "=" in part)
            source = curve_fingerprint(curves[c], (grid.calendar_dates[0],), (0.,))
            if fields.get("source_curve_sha256") != source:
                raise ValueError("calibrated model source curve differs from simulation curve")
    labels = tuple([f"IR:{c}" for c in sorted(params.ir_params)] + [f"FX:{pair}"])
    order = (labels.index(f"IR:{domestic}"), labels.index(f"IR:{foreign}"), labels.index(f"FX:{pair}"))
    correlation = tuple(tuple(params.correlation[i][j] for j in order) for i in order)
    knots, vols = params.fx_vols[pair]
    spec = DomesticGaussianSpec(params.ir_params[domestic], params.ir_params[foreign],
                                curves[domestic], curves[foreign], knots, vols, correlation)
    count, dates = len(stream.path_ids), len(grid.model_times)
    state = np.zeros((5, dates, count))
    state[4, 0] = log(spot)
    draws = stream.draws()
    hd, hf = LGM1F(spec.domestic).H, LGM1F(spec.foreign).H
    for step, (start, end) in enumerate(zip(grid.model_times, grid.model_times[1:])):
        moments = domestic_transition(spec, start, end, 0., 0.)
        factor = moments.rank_factor()
        innovation = factor @ draws[step, :factor.shape[1]]
        state[0, step+1] = state[0, step] + moments.mean[0] + innovation[0]
        state[1, step+1] = state[1, step] + moments.mean[1] + innovation[1]
        state[2, step+1] = (state[2, step] + moments.mean[2]
                            + (hd(end)-hd(start))*state[0, step] + innovation[2])
        state[3, step+1] = (state[3, step] + moments.mean[3]
                            + (hf(end)-hf(start))*state[1, step] + innovation[3])
        state[4, step+1] = (state[4, step] + state[2, step+1]-state[2, step]
                            - state[3, step+1]+state[3, step]
                            - .5*moments.covariance[4][4] + innovation[4])
    identity = ScenarioIdentity(run_id, domestic, domestic, DOMESTIC_BANK_ACCOUNT,
                                grid.calendar_dates[0], grid.model_clock, stream.path_ids)
    return DomesticGaussianPaths(grid, identity, foreign, state[0], state[1], state[2],
                                 state[3], state[4],
                                 tuple(parameter_fingerprint(params.ir_params[c]) for c in (domestic, foreign)),
                                 fingerprints, model_spec_fingerprint(params), stream.algorithm, stream.seed)
