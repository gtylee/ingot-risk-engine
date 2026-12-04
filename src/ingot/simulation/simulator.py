"""Seeded LGM and deterministic-rate FX path generation."""
from __future__ import annotations

from math import isfinite, log, sqrt
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ingot.curve_views import curve_fingerprint
from ingot.scenario_identity import ScenarioIdentity, canonical_day_counter
from .grid import SimulationConfig, SimulationGrid
from .lgm import DiscountCurve, LGM1F, parameter_fingerprint
from .multicurrency import MultiCcyLgmParams, _piecewise, model_spec_fingerprint
from .paths import ScenarioPaths, _grid_fingerprint


def _integrated_fx_variance(knots: tuple[float, ...], vols: tuple[float, ...],
                            start: float, end: float) -> float:
    edges = sorted({start, end, *(t for t in knots if start < t < end)})
    return sum(_piecewise(knots, vols, left) ** 2 * (right - left)
               for left, right in zip(edges, edges[1:]))


def simulate(params: MultiCcyLgmParams, curves: Mapping[str, DiscountCurve], spots: Mapping[str, float], grid: SimulationGrid, config: SimulationConfig, initial_rate_states: Mapping[str, float] | None = None) -> ScenarioPaths:
    """Simulate one LGM currency, or one FX pair with deterministic rate curves.

    For a single currency the LGM state uses exact integrated-variance
    increments. For one FX pair the rate curves are deterministic and quote
    per base spot has quote-measure drift ``f_quote - f_base`` in log space.
    Stochastic cross-currency IR/FX dynamics are rejected until a
    domestic-measure transition has been independently verified.
    """
    ir = tuple(sorted(params.ir_params))
    fx = tuple(sorted(params.fx_vols))
    if not ir or len(ir) > 2:
        raise ValueError("supported dynamics require one LGM currency or two deterministic FX rate curves")
    if len(ir) > 1 and not fx:
        raise ValueError("stochastic multi-currency LGM is unsupported")
    if fx and len(fx) != 1:
        raise ValueError("only one FX pair is supported")
    if fx and any(any(alpha != 0 for alpha in params.ir_params[c].alpha_values) for c in ir):
        raise ValueError("stochastic multi-currency IR/FX dynamics are unsupported; FX requires deterministic rate factors")
    if set(curves) < set(ir):
        raise ValueError("explicit discount and instantaneous-forward curves are required for every rate currency")
    for currency in ir:
        model_params = params.ir_params[currency]
        if (model_params.model_reference_date is not None
                and model_params.model_reference_date != grid.calendar_dates[0]):
            raise ValueError(f"LGM model reference date for {currency} must match the scenario grid")
        if (model_params.model_day_counter is not None
                and model_params.model_day_counter != grid.model_clock):
            raise ValueError(f"LGM model day counter for {currency} must match the scenario grid clock")
        if not model_params.provenance.strip():
            raise ValueError(f"LGM parameter provenance for {currency} must be non-empty")
        if model_params.provenance.startswith("calibrated-lgm:v1;"):
            fields = {}
            for part in model_params.provenance.split(";")[1:]:
                if "=" in part:
                    key, value = part.split("=", 1)
                    fields[key] = value
            required = ("source_curve_sha256", "quote_sha256", "calibration_sha256")
            if any(len(fields.get(key, "")) != 64 or any(c not in "0123456789abcdef" for c in fields[key]) for key in required):
                raise ValueError(f"calibrated LGM provenance for {currency} is incomplete")
            source_digest = curve_fingerprint(curves[currency], (grid.calendar_dates[0],), (0.0,))
            if source_digest != fields["source_curve_sha256"]:
                raise ValueError(f"simulation source curve digest for {currency} differs from the calibration curve")
    if fx:
        base, quote = fx[0].split("/")
        if set(ir) != {base, quote} or not {base, quote}.issubset(curves):
            raise ValueError("FX requires deterministic rate models and curves for both pair currencies")
        if config.base_currency.upper() != quote or config.measure_currency.upper() != quote or config.measure != "QUOTE_CURRENCY":
            raise ValueError("FX spot is quote per base; base_currency and quote-currency measure must equal the quote currency")
    elif len(ir) != 1 or config.base_currency.upper() != ir[0] or config.measure_currency.upper() != ir[0] or config.measure != "LGM":
        raise ValueError("single-currency LGM requires the LGM measure and base/measure currency equal to its currency")

    spotmap = {k.upper().replace("-", "/"): float(v) for k, v in spots.items()}
    if any(p not in spotmap or not isfinite(spotmap[p]) or spotmap[p] <= 0 for p in fx):
        raise ValueError("positive initial spot required for every configured FX pair")
    if any(not isfinite(float(v)) for v in (initial_rate_states or {}).values()):
        raise ValueError("initial rate states must be finite")
    if any(float(v) != 0.0 for v in (initial_rate_states or {}).values()):
        raise ValueError("fresh simulations require zero initial LGM states")
    for ccy in ir:
        if not np.isclose(curves[ccy].discount(0.0), 1.0, rtol=0.0, atol=1e-12):
            raise ValueError(f"initial discount curve for {ccy} must satisfy P0(0)=1")
    normalized_curves = {str(k).upper(): v for k, v in curves.items()}
    if len(normalized_curves) != len(curves):
        raise ValueError("curve currency keys must be unique ignoring case")
    curve_fingerprints = {}
    for currency, curve in normalized_curves.items():
        if canonical_day_counter(curve.day_counter) != grid.model_clock:
            raise ValueError(f"curve day counter for {currency} must match the scenario grid clock")
        curve_fingerprints[currency] = curve_fingerprint(curve, grid.calendar_dates, grid.model_times)

    output_times = grid.model_times
    rng = config.generator()
    paths = config.paths
    models = {c: LGM1F(params.ir_params[c]) for c in ir}
    state = {c: np.full(paths, float((initial_rate_states or {}).get(c, 0.0))) for c in ir}
    log_spot = {p: np.full(paths, np.log(spotmap[p])) for p in fx}
    rate_out = {c: np.zeros((len(output_times), paths)) for c in ir}
    fx_out = {p: np.zeros((len(output_times), paths)) for p in fx}
    for c in ir: rate_out[c][0] = state[c]
    for p in fx: fx_out[p][0] = spotmap[p]
    half = (paths + 1) // 2 if config.antithetic else paths

    for i, (t0, t1) in enumerate(zip(output_times, output_times[1:])):
        width = t1-t0
        draws = rng.standard_normal((len(ir) + len(fx), half))
        if config.antithetic: draws = np.concatenate((draws, -draws), axis=1)[:, :paths]
        for j, c in enumerate(ir):
            variance = models[c].zeta(t1)-models[c].zeta(t0)
            state[c] = state[c] + sqrt(max(variance, 0.0))*draws[j]
        for j, p in enumerate(fx, start=len(ir)):
            foreign_ccy, domestic_ccy = p.split("/")
            knots_fx, vols = params.fx_vols[p]
            variance = _integrated_fx_variance(knots_fx, vols, t0, t1)
            foreign_curve, domestic_curve = curves[foreign_ccy], curves[domestic_ccy]
            # Spot is domestic currency per foreign currency. Its exact
            # deterministic carry is P_foreign(0,t)/P_domestic(0,t).
            carry = (log(foreign_curve.discount(t1)) - log(foreign_curve.discount(t0))
                     - log(domestic_curve.discount(t1)) + log(domestic_curve.discount(t0)))
            log_spot[p] = log_spot[p] + carry - .5 * variance + sqrt(variance) * draws[j]
        for c in ir: rate_out[c][i + 1] = state[c]
        for p in fx: fx_out[p][i + 1] = np.exp(log_spot[p])

    nums = {c: np.vstack([models[c].numeraire(t, rate_out[c][i], curves[c]) for i, t in enumerate(output_times)]) for c in ir}
    # Normalize pathwise at the initial state, so every reported N(0) is one.
    for c in ir: nums[c] /= nums[c][0].copy()
    for arr in (*rate_out.values(), *fx_out.values(), *nums.values()): arr.setflags(write=False)
    path_ids = tuple(range(paths))
    identity = ScenarioIdentity(config.run_id, config.base_currency, config.measure_currency,
                                config.measure, grid.calendar_dates[0], grid.model_clock, path_ids)
    return ScenarioPaths(MappingProxyType(rate_out), MappingProxyType(fx_out), MappingProxyType(nums), grid,
                         path_ids, config.base_currency.upper(), config.measure_currency.upper(), config.measure, identity,
                         MappingProxyType({c: parameter_fingerprint(params.ir_params[c]) for c in ir}),
                         model_spec_fingerprint(params),
                         MappingProxyType(curve_fingerprints), _grid_fingerprint(grid))
