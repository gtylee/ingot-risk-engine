"""Pinned MinimalSetup path output backed by the generic ordered LGM kernel."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite, log
from typing import Protocol, runtime_checkable

import numpy as np

from ingot.curve_views import ContinuousCurveView, curve_fingerprint
from ingot.scenario_identity import ScenarioIdentity
from ingot.simulation.cross_asset_lgm import (
    CrossAssetLgmSpec, FxLgmFactor, cross_asset_transition,
)
from ingot.simulation.gaussian_integrals import psd_factor
from ingot.simulation.grid import SimulationGrid
from ingot.simulation.lgm import LGM1F, LGMParams, parameter_fingerprint
from ingot.simulation.sobol_bridge import SobolBridgeStream


_FACTOR_ORDER = ("IR:EUR", "IR:GBP", "FX:GBPEUR")
_PROCESS_CLOCK = "Actual/Actual (ISDA)"


class _LgmFit(Protocol):
    currency: str
    model_clock: str
    model_reference_date: date
    kappa: float
    alpha_times: tuple[float, ...]
    alpha_values: tuple[float, ...]


class _FxFit(Protocol):
    sigma_times: tuple[float, ...]
    sigma_values: tuple[float, ...]


@runtime_checkable
class _JointCalibration(Protocol):
    eur_fit: _LgmFit
    gbp_fit: _LgmFit
    fx_fit: _FxFit
    eur_params: LGMParams
    gbp_params: LGMParams
    eur_curve: ContinuousCurveView
    gbp_curve: ContinuousCurveView
    gbpeur_spot: float
    model_correlation: tuple[tuple[float, ...], ...]
    source_hashes: tuple[tuple[str, str], ...]
    fit_fingerprint: str
    process_clock: str
    measure: str


class _ResolvedPathInput(Protocol):
    model: object
    grid: SimulationGrid
    stream: SobolBridgeStream
    source_simulation_sha256: str


@dataclass(frozen=True, slots=True)
class MinimalSetupJointPaths:
    grid: SimulationGrid
    identity: ScenarioIdentity
    eur_state: np.ndarray
    gbp_state: np.ndarray
    log_gbpeur_spot: np.ndarray
    gbpeur_spot0: float
    eur_parameter_fingerprint: str
    gbp_parameter_fingerprint: str
    eur_curve_fingerprint: str
    gbp_curve_fingerprint: str
    calibration_fingerprint: str
    stream_algorithm: str
    stream_seed: int
    source_simulation_sha256: str
    source_factor_order: tuple[str, ...]
    source_measure: str

    def __post_init__(self):
        n_dates, n_paths = len(self.grid.model_times), len(self.identity.path_ids)
        if (self.identity.measure != "LGM" or self.identity.measure_currency != "EUR"
                or self.identity.base_currency != "EUR"
                or self.identity.clock_reference_date != self.grid.calendar_dates[0]
                or self.identity.day_counter != _PROCESS_CLOCK
                or self.grid.model_clock != _PROCESS_CLOCK
                or self.source_factor_order != _FACTOR_ORDER
                or self.source_measure != "LGM"
                or not isfinite(self.gbpeur_spot0) or self.gbpeur_spot0 <= 0):
            raise ValueError("MinimalSetup joint path identity, clock, or currency orientation differs")
        for name in ("eur_state", "gbp_state", "log_gbpeur_spot"):
            value = np.array(getattr(self, name), dtype=float, copy=True)
            if value.shape != (n_dates, n_paths) or not np.isfinite(value).all():
                raise ValueError(f"{name} must be finite [date,path]")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        if (np.any(self.eur_state[0] != 0) or np.any(self.gbp_state[0] != 0)
                or not np.allclose(self.log_gbpeur_spot[0], log(self.gbpeur_spot0),
                                   atol=1e-14, rtol=0)):
            raise ValueError("source LGM initial states or FX spot differ")
        if len(self.identity.path_ids) != len(set(self.identity.path_ids)):
            raise ValueError("path IDs must be unique")

    @property
    def fx_spot(self) -> np.ndarray:
        return np.exp(self.log_gbpeur_spot)

    @property
    def fx_pair(self) -> str:
        return "GBPEUR"


def _cross_asset_spec(calibration: _JointCalibration,
                      model_configuration=None, process_clock: str | None = None
                      ) -> CrossAssetLgmSpec:
    rate_parameters = {
        calibration.eur_fit.currency: calibration.eur_params,
        calibration.gbp_fit.currency: calibration.gbp_params,
    }
    rate_curves = {
        calibration.eur_fit.currency: calibration.eur_curve,
        calibration.gbp_fit.currency: calibration.gbp_curve,
    }
    if model_configuration is None:
        currencies = (calibration.eur_fit.currency, calibration.gbp_fit.currency)
        domestic = calibration.eur_fit.currency
        fx_order = ((calibration.gbp_fit.currency, domestic),)
    else:
        currencies = tuple(model_configuration.currencies)
        domestic = model_configuration.domestic_currency
        fx_order = tuple((item.foreign_currency, item.domestic_currency)
                         for item in model_configuration.fx_models)
    if set(currencies) != set(rate_parameters) or len(fx_order) != 1:
        raise ValueError("MinimalSetup path adapter requires its two fitted rates and one FX factor")
    fx = tuple(FxLgmFactor(foreign, quote,
        calibration.fx_fit.sigma_times, calibration.fx_fit.sigma_values)
        for foreign, quote in fx_order)
    return CrossAssetLgmSpec(domestic, currencies,
        tuple((currency, rate_parameters[currency]) for currency in currencies),
        tuple((currency, rate_curves[currency]) for currency in currencies),
        fx, calibration.model_correlation, calibration.measure,
        process_clock or calibration.process_clock)


def _transition_moments(calibration: _JointCalibration,
                         start: float, end: float) -> tuple[np.ndarray, np.ndarray]:
    """Source test hook delegating exact moments to the generic LGM kernel."""
    moments = cross_asset_transition(_cross_asset_spec(calibration), start, end)
    return np.asarray(moments.mean), np.asarray(moments.covariance)


def _check_source(calibration: _JointCalibration,
                  source: _ResolvedPathInput, path_count: int) -> None:
    if not isinstance(calibration, _JointCalibration):
        raise TypeError("source-calibrated MinimalSetup joint model required")
    if (isinstance(path_count, bool) or not isinstance(path_count, int)
            or path_count <= 0 or path_count > 1000):
        raise ValueError("MinimalSetup Sobol path prefix must be between 1 and 1000")
    if not isinstance(source.grid, SimulationGrid) or not isinstance(source.stream, SobolBridgeStream):
        raise TypeError("resolved typed MinimalSetup grid and random stream are required")
    model = source.model.cross_asset
    if (source.source_simulation_sha256 != dict(calibration.source_hashes).get("engine/simulation.xml")
            or model.currencies != (calibration.eur_fit.currency, calibration.gbp_fit.currency)
            or model.domestic_currency != calibration.eur_fit.currency
            or model.factor_order != _FACTOR_ORDER
            or model.measure != calibration.measure
            or model.correlation != calibration.model_correlation
            or source.grid.model_clock != source.model.process.day_counter
            or source.stream.factor_order != model.factor_order
            or source.stream.model_times != source.grid.model_times
            or source.stream.path_ids != tuple(range(source.model.process.samples))):
        raise ValueError("resolved ORE model input differs from joint calibration identity")
    if (calibration.eur_curve.reference_date != source.grid.calendar_dates[0]
            or calibration.gbp_curve.reference_date != source.grid.calendar_dates[0]):
        raise ValueError("calibrated curves and source process grid use different reference dates")


def simulate_minimal_setup_joint(
    calibration: _JointCalibration,
    source: _ResolvedPathInput,
    *,
    path_count: int = 1000,
    run_id: str = "minimalsetup-joint-lgm",
) -> MinimalSetupJointPaths:
    """Apply the source stream to generic ordered multi-currency LGM transitions."""
    _check_source(calibration, source, path_count)
    if not run_id.strip():
        raise ValueError("joint path run_id must be nonempty")
    grid, stream = source.grid, source.stream
    spec = _cross_asset_spec(calibration, source.model.cross_asset, grid.model_clock)
    draws = stream.draws(path_count=path_count)
    n_dates = len(grid.model_times)
    states = {currency: np.zeros((n_dates, path_count), dtype=float)
              for currency in spec.currencies}
    fx_states = {factor.pair: np.empty((n_dates, path_count), dtype=float)
                 for factor in spec.fx_factors}
    for factor in spec.fx_factors:
        fx_states[factor.pair][0] = log(calibration.gbpeur_spot)
    models = {currency: LGM1F(params) for currency, params in spec.rate_params}

    for step, (start, end) in enumerate(zip(grid.model_times, grid.model_times[1:])):
        moments = cross_asset_transition(spec, start, end)
        covariance = np.asarray(moments.covariance)
        try:
            # ORE's NoSalvaging process uses the lower-triangular source order.
            factor = np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError:
            factor = psd_factor(covariance)
        innovations = factor @ draws[step, :factor.shape[1], :]
        for rate_index, currency in enumerate(spec.currencies):
            states[currency][step + 1] = (states[currency][step]
                + moments.mean[rate_index] + innovations[rate_index])
        for fx_index, fx_factor in enumerate(spec.fx_factors):
            base, quote = fx_factor.base_currency, fx_factor.quote_currency
            domestic_change = models[quote].H(end) - models[quote].H(start)
            foreign_change = models[base].H(end) - models[base].H(start)
            row = len(spec.currencies) + fx_index
            fx_states[fx_factor.pair][step + 1] = (
                fx_states[fx_factor.pair][step] + moments.mean[row]
                + domestic_change * states[quote][step]
                - foreign_change * states[base][step] + innovations[row])

    dates = grid.calendar_dates
    eur_currency, gbp_currency = calibration.eur_fit.currency, calibration.gbp_fit.currency
    eur_curve_times = tuple(calibration.eur_curve.time_from_date(day) for day in dates)
    gbp_curve_times = tuple(calibration.gbp_curve.time_from_date(day) for day in dates)
    eur_curve_fp = curve_fingerprint(calibration.eur_curve, dates, eur_curve_times)
    gbp_curve_fp = curve_fingerprint(calibration.gbp_curve, dates, gbp_curve_times)
    identity = ScenarioIdentity(run_id, eur_currency, eur_currency, calibration.measure,
        dates[0], grid.model_clock, tuple(range(path_count)))
    return MinimalSetupJointPaths(grid, identity, states[eur_currency], states[gbp_currency],
        fx_states[spec.fx_factors[0].pair], calibration.gbpeur_spot,
        parameter_fingerprint(calibration.eur_params),
        parameter_fingerprint(calibration.gbp_params), eur_curve_fp, gbp_curve_fp,
        calibration.fit_fingerprint, stream.algorithm, stream.seed,
        source.source_simulation_sha256, stream.factor_order, calibration.measure)


__all__ = ["MinimalSetupJointPaths", "simulate_minimal_setup_joint"]
