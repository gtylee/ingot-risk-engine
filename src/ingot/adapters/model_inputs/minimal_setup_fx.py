"""Resolve source FX target and correlation configuration into typed inputs."""
from __future__ import annotations

from datetime import date
from typing import Protocol

from ingot.calibration.minimal_setup.fx_fit import FxCalibrationInput, FxOptionMarketTarget
from ingot.adapters.model_inputs.minimal_setup import MinimalSetupRunModelContext


class _SourceFxTarget(Protocol):
    expiry: date
    tenor: str
    gbpeur_spot: float
    strike_atmf: float
    target_eur_per_gbp: float
    date_forward: float
    helper_forward: float


class _SourceFxClosure(Protocol):
    asof: date
    targets: tuple[_SourceFxTarget, ...]
    source_hashes: tuple[tuple[str, str], ...]


def resolve_minimal_setup_fx_calibration_input(
    model_context: MinimalSetupRunModelContext,
    source_closure: _SourceFxClosure,
    *,
    domestic_rate_factor: str,
    foreign_rate_factor: str,
    fx_factor: str,
    model_day_counter: str,
    domestic_curve_digest: str,
    foreign_curve_digest: str,
) -> FxCalibrationInput:
    """Bind source premiums and declared correlations without fitting them."""
    if not isinstance(model_context, MinimalSetupRunModelContext):
        raise TypeError("source-bound MinimalSetup run model context is required")
    model_context.assert_current()
    hashes = dict(source_closure.source_hashes)
    if hashes.get("simulation.xml") != model_context.source_simulation_sha256:
        raise ValueError("FX target source and selected correlation source differ")
    factors = (domestic_rate_factor, foreign_rate_factor, fx_factor)
    if len(set(factors)) != len(factors) or any(not x.strip() for x in factors):
        raise ValueError("three distinct resolved driver factors are required")
    digests = (domestic_curve_digest, foreign_curve_digest)
    if any(len(value) != 64 or any(c not in "0123456789abcdef" for c in value)
           for value in digests):
        raise ValueError("resolved domestic and foreign curve digests are required")
    correlations = model_context.correlation_for(factors, require_explicit_pairs=True)
    targets = tuple(FxOptionMarketTarget(
        expiry=target.expiry,
        spot=target.gbpeur_spot,
        strike=target.strike_atmf,
        target_price=target.target_eur_per_gbp,
        quote_id=target.tenor,
        expected_forward=target.date_forward,
        call=target.strike_atmf >= target.helper_forward,
    ) for target in source_closure.targets)
    return FxCalibrationInput(
        source_closure.asof, model_day_counter, targets,
        correlations,
        tuple(source_closure.source_hashes),
        (("domestic", domestic_curve_digest), ("foreign", foreign_curve_digest)),
    )


__all__ = ["resolve_minimal_setup_fx_calibration_input"]
