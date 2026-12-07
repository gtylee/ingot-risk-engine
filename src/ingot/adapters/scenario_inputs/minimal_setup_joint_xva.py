"""Source-bound MinimalSetup EUR swap marks on the joint EUR/GBP/FX paths."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ingot.adapters.model_inputs.minimal_setup_joint import (
    MinimalSetupJointCalibration,
    calibrate_minimal_setup_joint,
)
from ingot.adapters.model_inputs.minimal_setup import (
    MinimalSetupRunModelContext, build_minimal_setup_joint_path_input,
    resolve_minimal_setup_run_model_context,
)
from ingot.curve_views import curve_fingerprint
from ingot.exposure.kernels import NettingAssignments, TradeMarkCube
from ingot.adapters.model_inputs.minimal_setup_eur import (
    MinimalSetupActualCurveBasket,
    build_minimal_setup_actual_eur_basket,
)
from ingot.adapters.market_inputs.minimal_setup_credit import (
    MinimalSetupCreditFundingClosure,
    build_minimal_setup_credit_funding_closure,
)
from ingot.portfolio_cube import PortfolioValuationCube
from ingot.adapters.product_inputs.minimal_setup_portfolio import (
    MinimalSetupPortfolioDiagnostic,
    value_original_minimal_setup_portfolio,
)
from ingot.scenario_identity import ScenarioIdentity
from ingot.simulation.grid import SimulationGrid
from ingot.simulation.lgm import LGM1F, parameter_fingerprint
from ingot.adapters.scenario_inputs.minimal_setup_joint_paths import (
    MinimalSetupJointPaths,
    simulate_minimal_setup_joint,
)
from .minimal_setup_sobol_observation import _observation_marks
from .minimal_setup_xva import _observations
from ingot.adapters.minimal_setup_request import MinimalSetupRequest
from ingot.adapters.minimal_setup_market import MinimalSetupRunMarketContext


_SOURCE_FILES = (
    "ore.xml", "simulation.xml", "curveconfig.xml", "conventions.xml",
    "todaysmarket.xml", "market_20160205_flat.txt", "fixings_20160205.txt",
    "netting.xml", "portfolio_swap.xml", "pricingengine.xml",
)
_CURVE_FILES = ("curveconfig.xml", "conventions.xml", "todaysmarket.xml",
                "market_20160205_flat.txt")
_THROUGH_DATE = date(2080, 12, 31)


def _source_hashes(root: Path | MinimalSetupRequest) -> tuple[tuple[str, str], ...]:
    if isinstance(root, MinimalSetupRequest):
        root.validate_source_files()
        return tuple(sorted((name, root.source_sha256[name]) for name in _SOURCE_FILES))
    values = []
    for name in _SOURCE_FILES:
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"MinimalSetup source {name} must be a regular file")
        values.append((name, sha256(path.read_bytes()).hexdigest()))
    return tuple(sorted(values))


@dataclass(frozen=True, slots=True)
class JointEurObservationView:
    """EUR-only observation adapter that retains the joint run's identity."""

    grid: SimulationGrid
    identity: ScenarioIdentity
    rate_states: Mapping[str, np.ndarray]
    model_fingerprints: Mapping[str, str]
    curve_fingerprints: Mapping[str, str]
    source_curve_times: tuple[float, ...]

    def __post_init__(self) -> None:
        states = np.array(self.rate_states["EUR"], dtype=float, copy=True)
        model = dict(self.model_fingerprints)
        curves = dict(self.curve_fingerprints)
        times = tuple(float(value) for value in self.source_curve_times)
        expected = (len(self.grid.calendar_dates), len(self.identity.path_ids))
        if (states.shape != expected or not np.isfinite(states).all()
                or self.identity.measure != "LGM"
                or self.identity.base_currency != "EUR"
                or self.identity.measure_currency != "EUR"
                or self.identity.clock_reference_date != self.grid.calendar_dates[0]
                or self.identity.day_counter != self.grid.model_clock
                or set(model) != {"EUR"} or set(curves) != {"EUR"}
                or len(times) != expected[0]
                or any(not np.isfinite(value) or value < 0 for value in times)
                or any(b <= a for a, b in zip(times, times[1:]))):
            raise ValueError("joint EUR observation view identity, clock, or arrays differ")
        states.setflags(write=False)
        object.__setattr__(self, "rate_states", MappingProxyType({"EUR": states}))
        object.__setattr__(self, "model_fingerprints", MappingProxyType(model))
        object.__setattr__(self, "curve_fingerprints", MappingProxyType(curves))
        object.__setattr__(self, "source_curve_times", times)


@dataclass(frozen=True, slots=True)
class MinimalSetupJointXvaRun:
    """Immutable pathwise result with raw marks and its complete source chain."""

    contract: MinimalSetupPortfolioDiagnostic
    actual: MinimalSetupActualCurveBasket
    calibration: MinimalSetupJointCalibration
    paths: MinimalSetupJointPaths
    raw_marks_eur: np.ndarray
    paid_eur: np.ndarray
    numeraires_eur: np.ndarray
    portfolio_cube: PortfolioValuationCube
    credit_market: MinimalSetupCreditFundingClosure
    source_input_sha256: tuple[tuple[str, str], ...]
    comparison_input_sha256: tuple[tuple[str, str], ...] | None
    backfilled_coupon_count: int
    scope: str = (
        "source-bound joint EUR/GBP/GBPEUR LGM paths; one EUR swap mark; "
        "ORE sampled-tenor market; diagnostic, native XVA parity not established"
    )

    def __post_init__(self) -> None:
        marks = np.array(self.raw_marks_eur, dtype=float, copy=True)
        paid = np.array(self.paid_eur, dtype=float, copy=True)
        numeraires = np.array(self.numeraires_eur, dtype=float, copy=True)
        shape = (len(self.paths.grid.calendar_dates), len(self.paths.identity.path_ids))
        source_names = tuple(name for name, _ in self.source_input_sha256)
        source_digests = tuple(digest for _, digest in self.source_input_sha256)
        comparison_names = (tuple(name for name, _ in self.comparison_input_sha256)
                            if self.comparison_input_sha256 is not None else ())
        comparison_digests = (tuple(digest for _, digest in self.comparison_input_sha256)
                              if self.comparison_input_sha256 is not None else ())
        if (marks.shape != shape or paid.shape != shape or numeraires.shape != shape
                or not np.isfinite(marks).all() or not np.isfinite(paid).all()
                or not np.isfinite(numeraires).all() or np.any(numeraires <= 0)
                or not np.allclose(numeraires[0], 1.0, rtol=0.0, atol=1e-12)
                or not np.all(marks[0] == self.contract.npv)
                or self.portfolio_cube.marks.identity != self.paths.identity
                or self.portfolio_cube.marks.dates != self.paths.grid.calendar_dates
                or self.portfolio_cube.ordinary_t0 != (self.contract.npv,)
                or self.portfolio_cube.marks.trade_ids != (self.contract.trade_id,)
                or self.credit_market.asof != self.contract.asof
                or self.backfilled_coupon_count < 0
                or len(source_names) != len(set(source_names))
                or set(source_names) != set(_SOURCE_FILES)
                or any(len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
                       for digest in source_digests)
                or (self.comparison_input_sha256 is not None
                    and (len(comparison_names) != len(set(comparison_names))
                         or set(comparison_names) != set(_SOURCE_FILES)
                         or any(len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
                                for digest in comparison_digests)))):
            raise ValueError("joint MinimalSetup result arrays or source bindings differ")
        for name, value in (("raw_marks_eur", marks), ("paid_eur", paid),
                            ("numeraires_eur", numeraires)):
            value.setflags(write=False)
            object.__setattr__(self, name, value)

    @property
    def observation_dates(self) -> tuple[date, ...]:
        return self.paths.grid.calendar_dates[1:]

    @property
    def stream_fingerprint(self) -> str:
        payload = (self.paths.stream_algorithm, self.paths.stream_seed,
                   self.paths.grid.model_times, self.paths.source_factor_order,
                   self.paths.identity.path_ids)
        return sha256(repr(payload).encode("utf-8")).hexdigest()

    @property
    def state_sha256(self) -> dict[str, str]:
        return {
            "EUR": sha256(self.paths.eur_state.tobytes(order="C")).hexdigest(),
            "GBP": sha256(self.paths.gbp_state.tobytes(order="C")).hexdigest(),
            "GBPEUR": sha256(self.paths.log_gbpeur_spot.tobytes(order="C")).hexdigest(),
        }


def _observation_view(paths: MinimalSetupJointPaths,
                      actual: MinimalSetupActualCurveBasket,
                      calibration: MinimalSetupJointCalibration) -> JointEurObservationView:
    dates = paths.grid.calendar_dates
    source = actual.discount.source
    source_times = tuple(float(source.time_from_date(day)) for day in dates)
    eur_curve_digest = curve_fingerprint(source, dates, source_times)
    calibration_curve_digest = curve_fingerprint(
        calibration.eur_curve, dates, source_times)
    if (paths.calibration_fingerprint != calibration.fit_fingerprint
            or paths.eur_parameter_fingerprint != parameter_fingerprint(calibration.eur_params)
            or paths.eur_curve_fingerprint != eur_curve_digest
            or calibration_curve_digest != eur_curve_digest
            or dates[0] != actual.closure.snapshot.asof):
        raise ValueError("joint path calibration and EUR observation market differ")
    return JointEurObservationView(
        paths.grid, paths.identity, {"EUR": paths.eur_state},
        {"EUR": paths.eur_parameter_fingerprint},
        {"EUR": paths.eur_curve_fingerprint}, source_times)


def run_minimal_setup_joint_xva(
    source_input: Path | MinimalSetupRequest,
    comparison_input: Path | None = None,
    *,
    path_count: int = 1000,
    run_id: str,
    calibration: MinimalSetupJointCalibration | None = None,
    market_context: MinimalSetupRunMarketContext | None = None,
    model_context: MinimalSetupRunModelContext | None = None,
) -> MinimalSetupJointXvaRun:
    """Fit source EUR/GBP/FX markets, simulate the original grid, and value one swap.

    A resolved request is authoritative for active source paths and roles. The
    two-root diagnostic form is for independently supplied raw source snapshots.
    """
    resolved_request = (source_input if isinstance(source_input, MinimalSetupRequest)
                        else None)
    if resolved_request is not None:
        if comparison_input is not None:
            raise ValueError("a resolved request is the complete joint XVA source contract")
        resolved_request.validate_source_files()
        if market_context is not None:
            market_context.validate(resolved_request)
        if not resolved_request.simulation_active:
            raise ValueError("joint XVA requires active simulation and XVA analytics")
        native = companion = resolved_request.input_root
    else:
        if comparison_input is None:
            raise ValueError("both raw source roots are required for two-source joint XVA")
        native, companion = Path(source_input), Path(comparison_input)
    if (native.is_symlink() or companion.is_symlink()
            or not run_id or not run_id.strip()
            or isinstance(path_count, bool) or not isinstance(path_count, int)
            or not 1 <= path_count <= 1000):
        raise ValueError("regular source roots, explicit run ID, and 1–1000 paths are required")
    if resolved_request is None:
        if market_context is not None:
            raise ValueError("run-scoped MinimalSetup market context requires its resolved request")
        from ingot.adapters.minimal_setup_request import (
            resolve_minimal_setup_request_from_input_root,
        )
        native_request = resolve_minimal_setup_request_from_input_root(native)
        companion_request = resolve_minimal_setup_request_from_input_root(companion)
        if (not native_request.simulation_active or not companion_request.simulation_active
                or native_request.resolved_market_signature != companion_request.resolved_market_signature):
            raise ValueError("source and comparison requests resolve to different market roles")
    else:
        native_request = companion_request = resolved_request
    native_hashes, companion_hashes = _source_hashes(native_request), _source_hashes(companion_request)
    native_map, companion_map = dict(native_hashes), dict(companion_hashes)
    if (any(native_map[name] != companion_map[name]
                   for name in set(_SOURCE_FILES) - {"ore.xml"})):
            raise ValueError("source and comparison MinimalSetup files differ outside the entrypoint")

    if model_context is None:
        model_context = resolve_minimal_setup_run_model_context(native_request)
    else:
        model_context.validate_source_input(native_request)
    model_context.validate_source_input(companion_request)

    if resolved_request is not None and market_context is not None:
        pricing = market_context.role("pricing")
        contract = value_original_minimal_setup_portfolio(
            resolved_request, eur_closure=pricing.eur, gbp_fx_closure=pricing.gbp_fx)
    else:
        contract = (value_original_minimal_setup_portfolio(resolved_request)
                if resolved_request is not None
                else value_original_minimal_setup_portfolio(native, companion))
    actual = build_minimal_setup_actual_eur_basket(
        resolved_request or native, through_date=_THROUGH_DATE,
        market_context=market_context, model_context=model_context)
    if calibration is None:
        calibration = calibrate_minimal_setup_joint(
            resolved_request or native,
            None if resolved_request is not None else companion,
            through_date=_THROUGH_DATE,
            max_alpha=0.2, max_sigma=0.5,
            market_context=market_context, model_context=model_context)
    if not isinstance(calibration, MinimalSetupJointCalibration):
        raise TypeError("source-bound MinimalSetup joint calibration required")
    calibration_sources = dict(calibration.source_hashes)
    if (calibration_sources.get("eur-calibration/ore.xml") != native_map["ore.xml"]
            or calibration_sources.get("gbp-calibration/ore.xml") != companion_map["ore.xml"]
            or calibration_sources.get("eur-calibration/simulation.xml") != native_map["simulation.xml"]
            or calibration_sources.get("gbp-calibration/simulation.xml") != companion_map["simulation.xml"]
            or any(calibration_sources.get(f"eur-calibration/{name}") != native_map[name]
                   for name in _CURVE_FILES)
            or any(calibration_sources.get(f"gbp-calibration/{name}") != companion_map[name]
                   for name in _CURVE_FILES)):
        raise ValueError("joint calibration provenance does not match the resolved source inputs")
    if (dict(contract.eur_source_hashes) != dict(actual.closure.source_hashes)
            or any(dict(contract.gbp_fx_source_hashes).get(name) != companion_map[name]
                   for name in _CURVE_FILES)):
        raise ValueError("MinimalSetup trade and calibrated EUR/GBP market sources differ")

    path_input = build_minimal_setup_joint_path_input(resolved_request or native,
        asof=contract.asof, path_count=path_count,
        expected_simulation_sha256=calibration_sources["eur-calibration/simulation.xml"],
        model_context=model_context)
    paths = simulate_minimal_setup_joint(
        calibration, path_input, path_count=path_count, run_id=run_id)
    expected_grid = (contract.asof, *_observations(resolved_request or native, contract.asof))
    if paths.grid.calendar_dates != expected_grid:
        raise ValueError("joint scenario grid differs from the original 81-step observation grid")
    view = _observation_view(paths, actual, calibration)
    model = LGM1F(calibration.eur_params)
    marks, paid, backfilled = _observation_marks(
        contract, actual, view, model,
        market_view="sampled_tenors", ore_process_compatibility=True)
    numeraires = np.vstack([
        model.numeraire(time, state, actual.discount.source)
        for time, state in zip(paths.grid.model_times, paths.eur_state)
    ])
    if (not np.isfinite(numeraires).all() or np.any(numeraires <= 0)
            or not np.allclose(numeraires[0], 1.0, rtol=0.0, atol=1e-12)
            or not np.all(marks[0] == contract.npv)
            or not np.allclose(marks[-1], 0.0, rtol=0.0, atol=1e-10)):
        raise ArithmeticError("joint EUR numeraire, ordinary t0, or maturity identity failed")

    ids, dates, identity = paths.identity.path_ids, paths.grid.calendar_dates, paths.identity
    mark_cube = TradeMarkCube(
        (contract.trade_id,), dates,
        (tuple(tuple(float(value) for value in marks[:, path])
               for path in range(path_count)),),
        "EUR", paths.grid.model_clock, ids, identity)
    cube = PortfolioValuationCube(
        mark_cube, NettingAssignments((contract.trade_id,), ("CPTY_A",)),
        (contract.npv,))
    credit_market = build_minimal_setup_credit_funding_closure(
        resolved_request or companion_request, market_context=market_context)
    credit_sources = dict(credit_market.source_hashes)
    if (any(credit_sources.get(name) != native_map[name] for name in _CURVE_FILES)
            or any(credit_sources.get(name) != companion_map[name]
                   for name in _CURVE_FILES)):
        raise ValueError("source credit and trade scenarios do not share the exact market files")
    return MinimalSetupJointXvaRun(
        contract, actual, calibration, paths, marks, paid, numeraires, cube,
        credit_market, native_hashes,
        None if resolved_request is not None else companion_hashes, backfilled)


__all__ = ["JointEurObservationView", "MinimalSetupJointXvaRun",
           "run_minimal_setup_joint_xva"]
