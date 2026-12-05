"""Source-convention EUR/GBP LGM and GBPEUR cross-currency calibration.

This public module assembles raw source-resolved inputs and re-exports the
calibration results and focused pricing helpers. It never loads PythonORE at
runtime or reads historical model output.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path

from ingot.calibration.minimal_setup.joint.common import (
    _date_df, _normal_cdf, _time,
)
from ingot.calibration.minimal_setup.joint.fx import (
    _black_price, _fit_source_fx, _fx_variance_order, _segments, _source_fx_price,
    cross_cclgm_fx_variance,
)
from ingot.calibration.minimal_setup.gbp import (
    MinimalGbpSwaptionBasket, build_minimal_gbp_swaption_basket,
)
from ingot.calibration.minimal_setup.joint.gbp import (
    _price_ore_prorata, _pro_rata_data, fit_minimal_gbp_ore_prorata,
)
from ingot.calibration.minimal_setup.joint.types import (
    MinimalSetupJointCalibration, MinimalSetupSourceFxFit, MinimalSetupSourceLgmFit,
    _CURRENCIES, _RHO_EUR_GBP, _SOURCE_SIMULATION_SHA256,
    _merge_namespaced_source_hashes, _valid_namespaced_source_hashes,
)
from ingot.calibration.minimal_setup.ore_prorata import fit_minimal_eur_ore_convention
from ingot.curve_views import ContinuousCurveView
from ingot.market.minimal_setup import (
    MinimalSetupActualCurveBasket, build_minimal_setup_actual_eur_basket,
)
from ingot.market.minimal_setup_fx_vol import (
    MinimalFxTarget, MinimalFxVolClosure, build_minimal_setup_eurgbp_fx_vol,
)
from ingot.simulation.lgm import LGM1F, LGMParams
from ingot.simulation.lgm_coordinates import effective_alpha

def calibrate_minimal_setup_joint(eur_source_input: str | Path,
                                 gbp_source_input: str | Path, *,
                                 through_date: date = date(2060, 1, 1),
                                 max_alpha: float = 0.2,
                                 max_sigma: float = 0.5) -> MinimalSetupJointCalibration:
    """Resolve and independently fit the source EUR/GBP LGM and GBPEUR FX model."""
    eur_root, gbp_root = Path(eur_source_input), Path(gbp_source_input)
    eur_actual = build_minimal_setup_actual_eur_basket(eur_root, through_date=through_date)
    gbp_basket = build_minimal_gbp_swaption_basket(gbp_root)
    fx_targets = build_minimal_setup_eurgbp_fx_vol(eur_root, gbp_root)
    simulation_sha = dict(fx_targets.source_hashes).get("simulation.xml")
    if simulation_sha != _SOURCE_SIMULATION_SHA256:
        raise ValueError("joint calibration requires the pinned MinimalSetup simulation source")
    if (eur_actual.discount.reference_date != gbp_basket.discount_curve.reference_date
            or fx_targets.asof != eur_actual.discount.reference_date
            or dict(eur_actual.basket.observation.source_hashes).get("simulation.xml") != simulation_sha
            or dict(gbp_basket.source_hashes).get("simulation.xml") != simulation_sha):
        raise ValueError("joint calibration inputs do not share the pinned model date and simulation")
    eur_raw = fit_minimal_eur_ore_convention(eur_actual, eur_root, max_alpha=max_alpha)
    gbp_raw = fit_minimal_gbp_ore_prorata(gbp_basket, max_alpha=max_alpha)
    eur_basket_fp = sha256(repr((
        tuple(inst.quote for inst in eur_actual.basket.instruments),
        tuple(inst.target_price for inst in eur_actual.basket.instruments))).encode()).hexdigest()
    eur_fit = MinimalSetupSourceLgmFit("EUR", eur_raw.alpha_times, eur_raw.alpha_values,
        eur_raw.market_prices, eur_raw.model_prices, eur_raw.price_residuals,
        eur_raw.model_clock, eur_raw.source_curve_digest, eur_raw.projection_curve_digest,
        eur_raw.source_simulation_sha256, eur_basket_fp)
    eur_params, gbp_params = eur_fit.params, gbp_raw.params
    corr = ((1.0, _RHO_EUR_GBP, 0.0), (_RHO_EUR_GBP, 1.0, 0.0), (0.0, 0.0, 1.0))
    fx_fit = _fit_source_fx(fx_targets.targets, eur_params, gbp_params,
        eur_actual.discount.source, gbp_basket.discount_curve, corr,
        max_sigma=max_sigma)
    # Date-based model forwards must reproduce the dated forward used to create
    # the strike. Target helper forwards are retained separately because the
    # pinned helper uses the domestic curve's time overload for both currencies.
    if max(abs(f - t) for f, t in zip(fx_fit.model_forwards, fx_fit.date_forwards)) > 1e-10:
        raise ArithmeticError("source CrossCcyLGM date forward differs from source market curve forward")
    # The single direct-zero source curves extrapolate with the same log-linear
    # slope. Keep GBP's original calibration view for instrument checks, while
    # extending its immutable path view to the 81 x 6M process horizon.
    gbp_path_curve = replace(gbp_basket.discount_curve, horizon=50.0)
    # EUR inputs come from the Engine tree; GBP inputs come from the pinned
    # PythonORE tree. The FX closure repeats EUR inputs and carries the PythonORE
    # ore.xml under a descriptive alias, so map those references back to their
    # actual roots before merging. Same-identity duplicates must hash equally.
    fx_engine_refs = tuple((name, digest) for name, digest in fx_targets.source_hashes
                           if name != "gbp_pin_ore.xml")
    fx_pythonore_refs = tuple(("ore.xml", digest) for name, digest in fx_targets.source_hashes
                              if name == "gbp_pin_ore.xml")
    hashes = _merge_namespaced_source_hashes((
        ("engine", eur_actual.closure.source_hashes),
        ("pythonore-pin", gbp_basket.source_hashes),
        ("engine", fx_engine_refs),
        ("pythonore-pin", fx_pythonore_refs),
    ))
    fx_fit = MinimalSetupSourceFxFit(fx_fit.sigma_times, fx_fit.sigma_values,
        fx_fit.expiries, fx_fit.model_variances, fx_fit.market_prices,
        fx_fit.model_prices, fx_fit.price_residuals, fx_fit.target_forwards,
        fx_fit.date_forwards, fx_fit.model_forwards, fx_fit.strikes,
        fx_fit.option_types, fx_fit.domestic_discounts,
        fx_fit.eur_model_clock, fx_fit.gbp_model_clock,
        fx_fit.process_clock, fx_fit.correlation, hashes)
    fingerprint = sha256(repr((eur_fit, gbp_raw, fx_fit, hashes)).encode()).hexdigest()
    return MinimalSetupJointCalibration(eur_fit, gbp_raw, fx_fit,
        eur_params, gbp_params, eur_actual.discount.source,
        gbp_path_curve, build_minimal_setup_joint_spot(gbp_source_input),
        corr, hashes, fingerprint,
        (("EUR", "ACT/360"), ("GBP", "ACT/365F"), ("FX", "EUR-domestic ACT/360")))


def build_minimal_setup_joint_spot(gbp_source_input: str | Path) -> float:
    """Return the source EUR-per-GBP spot used by the ORE GBPEUR model."""
    from ingot.market.minimal_setup_gbp_fx import build_minimal_setup_gbp_fx_closure
    closure = build_minimal_setup_gbp_fx_closure(Path(gbp_source_input))
    if not isfinite(closure.gbp_per_eur) or closure.gbp_per_eur <= 0:
        raise ValueError("source GBP-per-EUR spot must be positive")
    return 1.0 / closure.gbp_per_eur

__all__ = [
    "MinimalSetupSourceLgmFit", "MinimalSetupSourceFxFit",
    "MinimalSetupJointCalibration", "fit_minimal_gbp_ore_prorata",
    "cross_cclgm_fx_variance", "calibrate_minimal_setup_joint",
    "build_minimal_setup_joint_spot",
]

# Preserve the original public module identity for serialized result objects.
for _result_type in (MinimalSetupSourceLgmFit, MinimalSetupSourceFxFit,
                     MinimalSetupJointCalibration):
    _result_type.__module__ = "ingot.calibration.minimal_setup_joint"
for _public_function in (fit_minimal_gbp_ore_prorata, cross_cclgm_fx_variance,
                         calibrate_minimal_setup_joint, build_minimal_setup_joint_spot):
    _public_function.__module__ = "ingot.calibration.minimal_setup_joint"
