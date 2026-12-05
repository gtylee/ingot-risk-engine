"""Three-factor, source-grid EUR/GBP/GBPEUR paths under the ORE LGM measure.

This is deliberately separate from ``simulate_domestic``: MinimalSetup omits
the measure setting and ORE's CrossAssetModel defaults to ``Measure::LGM``.
The simulator consumes the exact ORE Sobol bridge stream and source Actual/
Actual (ISDA) process dates, while each calibrated LGM retains its own curve
calibration clock.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import exp, isfinite, log
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from ingot.calibration.minimal_setup_joint import (
    MinimalSetupJointCalibration,
)
from ingot.curve_views import curve_fingerprint
from ingot.ore_definitions._grid import (
    _day_counter,
    _parse_grid_input,
    _resolve_grid,
)
from ingot.scenario_identity import ScenarioIdentity
from ingot.simulation.gaussian_integrals import psd_factor
from ingot.simulation.grid import SimulationGrid
from ingot.simulation.lgm import LGM1F, parameter_fingerprint
from ingot.simulation.lgm_coordinates import effective_alpha
from ingot.simulation.sobol_bridge import SobolBridgeStream


_FACTOR_ORDER = ("IR:EUR", "IR:GBP", "FX:GBPEUR")
_PROCESS_CLOCK = "Actual/Actual (ISDA)"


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
    source_factor_order: tuple[str, ...] = _FACTOR_ORDER
    source_measure: str = "LGM"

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


def _check_source(calibration: MinimalSetupJointCalibration, source_input: Path,
                  path_count: int) -> tuple[SimulationGrid, SobolBridgeStream, str]:
    if not isinstance(calibration, MinimalSetupJointCalibration):
        raise TypeError("source-calibrated MinimalSetup joint model required")
    if (isinstance(path_count, bool) or not isinstance(path_count, int)
            or path_count <= 0 or path_count > 1000):
        raise ValueError("MinimalSetup Sobol path prefix must be between 1 and 1000")
    simulation = source_input / "simulation.xml"
    if simulation.is_symlink() or not simulation.is_file():
        raise ValueError("regular source simulation.xml required")
    contents = simulation.read_bytes()
    digest = sha256(contents).hexdigest()
    if digest != dict(calibration.source_hashes).get("engine/simulation.xml"):
        raise ValueError("joint calibration and process simulation XML differ")
    parsed_xml = ET.fromstring(contents)
    parameter_node = parsed_xml.find("./Parameters")
    if parameter_node is None:
        raise ValueError("MinimalSetup Parameters section is missing")
    scenario_node = parameter_node.find("./Scenario")
    if scenario_node is None or (scenario_node.text or "").strip() != "Simple":
        raise ValueError("only the pinned Simple scenario setting is supported")
    source_calendar = parameter_node.find("./Calendar")
    if source_calendar is None or (source_calendar.text or "").strip() != "EUR,GBP":
        raise ValueError("only the pinned EUR,GBP date-grid calendar is supported")
    if (parameter_node.find("./DayCounter") is not None
            or (parameter_node.findtext("./Grid") or "").strip() != "81,6M"
            or (parameter_node.findtext("./Sequence") or "").strip() != "SobolBrownianBridge"
            or (parameter_node.findtext("./Seed") or "").strip() != "42"
            or (parameter_node.findtext("./Samples") or "").strip() != "1000"
            or (parameter_node.findtext("./Discretization") or "").strip() != "Exact"
            or (parameter_node.findtext("./Ordering") or "Steps").strip() != "Steps"
            or (parameter_node.findtext("./DirectionIntegers") or "JoeKuoD7").strip() != "JoeKuoD7"):
        raise ValueError("pinned process day counter, grid, or Sobol settings differ")
    if any(child.tag not in {"Grid", "Calendar", "Sequence", "Scenario", "Seed",
                             "Samples", "Discretization", "Ordering", "DirectionIntegers"}
           for child in parameter_node):
        raise ValueError("unsupported source process parameter")
    # ORE CalendarParser maps EUR -> TARGET and GBP -> UK, then constructs the
    # default JointCalendar, which joins holidays. Keep raw names hash-bound.
    grid_input = _parse_grid_input(parameter_node)
    resolved = _resolve_grid(grid_input, calibration.eur_params.model_reference_date,
        "TARGET,UK", _day_counter("Actual/Actual (ISDA)"), None, "ActualDate")
    if resolved.day_counter_name != _PROCESS_CLOCK:
        raise ValueError("source process grid must use Actual/Actual (ISDA)")
    model_node = parsed_xml.find("./CrossAssetModel")
    if model_node is None:
        raise ValueError("source CrossAssetModel configuration is required")
    raw_measure = (model_node.findtext("./Measure") or "").strip()
    currencies = tuple((node.text or "").strip() for node in model_node.findall("./Currencies/Currency"))
    if (raw_measure not in {"", "LGM"}
            or (model_node.findtext("./DomesticCcy") or "").strip() != "EUR"
            or currencies != ("EUR", "GBP")
            or (model_node.findtext("./Discretization") or "Exact").strip() != "Exact"
            or (model_node.findtext("./SalvagingAlgorithm") or "None").strip() != "None"):
        raise ValueError("source model must be EUR-domestic, EUR/GBP, Exact, LGM-measure and unsalvaged")
    model_correlations = {}
    for node in model_node.findall("./InstantaneousCorrelations/Correlation"):
        if len(node.attrib) != 2:
            raise ValueError("unsupported source correlation attributes")
        key = (node.attrib.get("factor1"), node.attrib.get("factor2"))
        if key in model_correlations:
            raise ValueError("duplicate source instantaneous correlation")
        try:
            model_correlations[key] = float((node.text or "").strip())
        except ValueError as exc:
            raise ValueError("invalid source instantaneous correlation") from exc
    if model_correlations != {
        ("IR:EUR", "IR:GBP"): 0.3,
        ("IR:EUR", "FX:GBPEUR"): 0.0,
        ("IR:GBP", "FX:GBPEUR"): 0.0,
    }:
        raise ValueError("source EUR/GBP/GBPEUR correlations differ")
    expected = {
        "calendar": "EUR,GBP", "day_counter": _PROCESS_CLOCK,
        "sequence": "SobolBrownianBridge", "seed": 42, "samples": 1000,
        "discretization": "Exact", "ordering": "Steps",
        "direction_integers": "JoeKuoD7",
    }
    actual = {
        "calendar": (source_calendar.text or "").strip(), "day_counter": resolved.day_counter_name,
        "sequence": (parameter_node.findtext("./Sequence") or "").strip(),
        "seed": int((parameter_node.findtext("./Seed") or "-1").strip()),
        "samples": int((parameter_node.findtext("./Samples") or "-1").strip()),
        "discretization": (parameter_node.findtext("./Discretization") or "").strip(),
        "ordering": (parameter_node.findtext("./Ordering") or "Steps").strip(),
        "direction_integers": (parameter_node.findtext("./DirectionIntegers") or "JoeKuoD7").strip(),
    }
    if actual != expected or grid_input.source != "81,6M":
        raise ValueError("source process clock, calendar, grid, or Sobol settings differ")
    if (calibration.eur_curve.reference_date != resolved.valuation_date
            or calibration.gbp_curve.reference_date != resolved.valuation_date
            or calibration.eur_curve.day_counter != "ACT/360"
            or calibration.gbp_curve.day_counter != "ACT/365F"):
        raise ValueError("calibrated source curves do not retain their currency-specific clocks")
    grid = SimulationGrid(resolved.dates, resolved.model_times, resolved.day_counter_name)
    stream = SobolBridgeStream(42, grid.model_times, _FACTOR_ORDER,
        tuple(range(1000)), "domestic_cross_asset")
    return grid, stream, digest


def _piece_segments(calibration: MinimalSetupJointCalibration,
                    start: float, end: float) -> tuple[float, ...]:
    eur, gbp = calibration.eur_params, calibration.gbp_params
    knots = {start, end}
    for params in (eur, gbp):
        knots.update(t for t in (*params.alpha_times, *params.kappa_times)
                     if start < t < end)
    knots.update(t for t in calibration.fx_fit.sigma_times if start < t < end)
    return tuple(sorted(knots))


def _sigma(calibration: MinimalSetupJointCalibration, time: float) -> float:
    return calibration.fx_fit.sigma_values[
        int(np.searchsorted(calibration.fx_fit.sigma_times, time, side="right"))]


def _transition_moments(calibration: MinimalSetupJointCalibration,
                         start: float, end: float) -> tuple[np.ndarray, np.ndarray]:
    """Source ``ExactDiscretization`` conditional mean and covariance for [EUR,GBP,FX]."""
    if not (isfinite(start) and isfinite(end) and 0 <= start < end):
        raise ValueError("joint process interval must be finite and increasing")
    eur, gbp = calibration.eur_params, calibration.gbp_params
    me, mg = LGM1F(eur), LGM1F(gbp)
    he_a, he_b = me.H(start), me.H(end)
    hg_a, hg_b = mg.H(start), mg.H(end)
    rho = np.asarray(calibration.model_correlation, dtype=float)
    if (rho.shape != (3, 3) or not np.isfinite(rho).all()
            or tuple(map(tuple, rho)) != ((1.0, 0.3, 0.0),
                                           (0.3, 1.0, 0.0),
                                           (0.0, 0.0, 1.0))):
        raise ValueError("source EUR/GBP/GBPEUR correlation matrix differs from MinimalSetup")

    covariance = np.zeros((3, 3), dtype=float)
    integrals = {"ee": 0.0, "gg": 0.0, "eg": 0.0, "sigma2": 0.0,
                 "es": 0.0, "gs": 0.0, "h_e2": 0.0, "h_g2": 0.0,
                 "h_eh_g": 0.0, "h_e_ag": 0.0, "h_g_ag2": 0.0}
    edges = _piece_segments(calibration, start, end)
    nodes, weights = np.polynomial.legendre.leggauss(64)
    for left, right in zip(edges, edges[1:]):
        midpoint = 0.5 * (left + right)
        ae, ag, sigma = (effective_alpha(eur, midpoint), effective_alpha(gbp, midpoint),
                         _sigma(calibration, midpoint))
        half = 0.5 * (right - left)
        points = 0.5 * (right + left) + half * nodes
        ws = half * weights
        h_e = np.asarray([me.H(float(t)) for t in points])
        h_g = np.asarray([mg.H(float(t)) for t in points])
        diffusion = np.zeros((len(points), 3, 3), dtype=float)
        diffusion[:, 0, 0] = ae
        diffusion[:, 1, 1] = ag
        diffusion[:, 2, 0] = (he_b - h_e) * ae
        diffusion[:, 2, 1] = -(hg_b - h_g) * ag
        diffusion[:, 2, 2] = sigma
        q_rows = np.einsum("nij,jk,nlk->nil", diffusion, rho, diffusion)
        covariance += np.einsum("n,nij->ij", ws, q_rows)
        width = right - left
        integrals["ee"] += ae * ae * width
        integrals["gg"] += ag * ag * width
        integrals["eg"] += ae * ag * width
        integrals["sigma2"] += sigma * sigma * width
        integrals["es"] += ae * sigma * width
        integrals["gs"] += ag * sigma * width
        integrals["h_e2"] += float(np.dot(ws, h_e * h_e)) * ae * ae
        integrals["h_g2"] += float(np.dot(ws, h_g * h_g)) * ag * ag
        integrals["h_eh_g"] += float(np.dot(ws, h_e * h_g)) * ae * ag
        integrals["h_e_ag"] += float(np.dot(ws, h_e)) * ae * ag
        integrals["h_g_ag2"] += float(np.dot(ws, h_g)) * ag * ag

    # The domestic factor variance has a closed-form variance-clock identity.
    # Keeping this value exact preserves the historical first Sobol coordinate.
    integrals["ee"] = me.zeta(end) - me.zeta(start)
    integrals["gg"] = mg.zeta(end) - mg.zeta(start)
    covariance[0, 0] = integrals["ee"]
    covariance[1, 1] = integrals["gg"]
    covariance[0, 1] = covariance[1, 0] = rho[0, 1] * integrals["eg"]

    if (not np.isfinite(covariance).all()
            or not np.allclose(covariance, covariance.T, atol=1e-13, rtol=0)):
        raise ArithmeticError("source joint covariance is nonfinite or asymmetric")
    covariance = 0.5 * (covariance + covariance.T)
    psd_factor(covariance)  # rank-aware PSD validation, without diagonal jitter

    # The LGM measure is the source default. EUR x has zero drift; foreign x
    # receives the LGM measure change induced by rho(EUR,GBP).
    mean_eur = 0.0
    mean_gbp = (-integrals["h_g_ag2"]
                + integrals["h_e_ag"] * rho[0, 1]
                - integrals["gs"] * rho[1, 2])
    curve_carry = log(float(calibration.gbp_curve.discount(end))
                      / float(calibration.gbp_curve.discount(start))
                      * float(calibration.eur_curve.discount(start))
                      / float(calibration.eur_curve.discount(end)))
    if not isfinite(curve_carry):
        raise ArithmeticError("source dated curve carry is nonfinite")
    integrated_h_e2 = integrals["h_e2"]
    integrated_h_g2 = integrals["h_g2"]
    # Exact source fx_expectation_1, specialized only by the source's 3-factor
    # configuration (which has no stochastic FX cross-correlations at all).
    mean_fx = curve_carry - 0.5 * integrals["sigma2"]
    mean_fx += 0.5 * (he_b**2 * me.zeta(end) - he_a**2 * me.zeta(start) - integrated_h_e2)
    mean_fx -= 0.5 * (hg_b**2 * mg.zeta(end) - hg_a**2 * mg.zeta(start) - integrated_h_g2)
    mean_fx += integrals["es"] * rho[0, 2]
    mean_fx -= hg_b * (-integrals["h_g_ag2"]
        + integrals["h_e_ag"] * rho[0, 1] - integrals["gs"] * rho[1, 2])
    mean_fx += -integrated_h_g2 + integrals["h_eh_g"] * rho[0, 1]
    means = np.asarray((mean_eur, mean_gbp, mean_fx), dtype=float)
    if not np.isfinite(means).all():
        raise ArithmeticError("source joint conditional mean is nonfinite")
    return means, covariance


def simulate_minimal_setup_joint(calibration: MinimalSetupJointCalibration,
                                 source_simulation_input: str | Path, *,
                                 path_count: int = 1000,
                                 run_id: str = "minimalsetup-joint-lgm") -> MinimalSetupJointPaths:
    """Generate the pinned EUR/GBP/GBPEUR source Sobol prefix under LGM measure."""
    source_root = Path(source_simulation_input)
    grid, stream, simulation_digest = _check_source(calibration, source_root, path_count)
    if not run_id.strip():
        raise ValueError("joint path run_id must be nonempty")
    draws = stream.draws(path_count=path_count)
    n_dates, n_paths = len(grid.model_times), path_count
    eur_states = np.zeros((n_dates, n_paths), dtype=float)
    gbp_states = np.zeros((n_dates, n_paths), dtype=float)
    log_fx = np.empty((n_dates, n_paths), dtype=float)
    log_fx[0, :] = log(calibration.gbpeur_spot)
    me, mg = LGM1F(calibration.eur_params), LGM1F(calibration.gbp_params)
    for step, (start, end) in enumerate(zip(grid.model_times, grid.model_times[1:])):
        means, covariance = _transition_moments(calibration, start, end)
        try:
            # QuantLib's source pseudoSqrt(NoSalvaging) is lower-triangular
            # Cholesky for a positive-definite matrix. Keeping this factor
            # order preserves the native EUR Sobol first-coordinate prefix.
            factor = np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError:
            factor = psd_factor(covariance)
        independent = draws[step, :factor.shape[1], :]
        innovations = factor @ independent
        eur_states[step + 1] = eur_states[step] + means[0] + innovations[0]
        gbp_states[step + 1] = gbp_states[step] + means[1] + innovations[1]
        log_fx[step + 1] = (log_fx[step] + means[2]
            + (me.H(end) - me.H(start)) * eur_states[step]
            - (mg.H(end) - mg.H(start)) * gbp_states[step]
            + innovations[2])
    dates = grid.calendar_dates
    # A source curve fingerprint uses its own explicit date map. That map is
    # intentionally different from the process Actual/Actual grid for both
    # EUR ACT/360 and GBP ACT/365F.
    eur_curve_times = tuple(calibration.eur_curve.time_from_date(day) for day in dates)
    gbp_curve_times = tuple(calibration.gbp_curve.time_from_date(day) for day in dates)
    eur_curve_fp = curve_fingerprint(calibration.eur_curve, dates, eur_curve_times)
    gbp_curve_fp = curve_fingerprint(calibration.gbp_curve, dates, gbp_curve_times)
    identity = ScenarioIdentity(run_id, "EUR", "EUR", "LGM", dates[0],
                                grid.model_clock, tuple(range(path_count)))
    return MinimalSetupJointPaths(grid, identity, eur_states, gbp_states, log_fx,
        calibration.gbpeur_spot, parameter_fingerprint(calibration.eur_params),
        parameter_fingerprint(calibration.gbp_params), eur_curve_fp, gbp_curve_fp,
        calibration.fit_fingerprint, stream.algorithm, stream.seed, simulation_digest)


__all__ = ["MinimalSetupJointPaths", "simulate_minimal_setup_joint"]
