"""Source-bound EUR/GBP model-input assembly and calibration orchestration."""
from __future__ import annotations

from dataclasses import replace
from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path

from ingot.adapters.model_inputs.minimal_setup import (
    MinimalSetupRunModelContext, resolve_minimal_setup_lgm_calibration,
    resolve_minimal_setup_run_model_context,
)
from ingot.adapters.minimal_setup_market import (
    MinimalSetupRunMarketContext, build_minimal_setup_gbp_fx_closure,
)
from ingot.adapters.model_inputs.minimal_setup_gbp import build_minimal_gbp_swaption_basket
from ingot.calibration.minimal_setup.joint.fx import _fit_source_fx
from ingot.calibration.minimal_setup.joint.gbp import fit_minimal_gbp_ore_prorata
from ingot.calibration.minimal_setup.joint.types import (
    MinimalSetupJointCalibration, MinimalSetupSourceFxFit, MinimalSetupSourceLgmFit,
    _merge_namespaced_source_hashes,
)
from ingot.calibration.minimal_setup.ore_prorata import fit_minimal_eur_ore_convention
from ingot.adapters.model_inputs.minimal_setup_eur import build_minimal_setup_actual_eur_basket
from ingot.adapters.market_inputs.minimal_setup_fx_vol import build_minimal_setup_eurgbp_fx_vol
from ingot.adapters.minimal_setup_request import MinimalSetupRequest


def calibrate_minimal_setup_joint(
                                 eur_source_input: str | Path | MinimalSetupRequest,
                                 gbp_source_input: str | Path | None = None, *,
                                 through_date: date = date(2060, 1, 1),
                                 max_alpha: float = 0.2,
                                 max_sigma: float = 0.5,
                                 market_context: MinimalSetupRunMarketContext | None = None,
                                 model_context: MinimalSetupRunModelContext | None = None,
                                 ) -> MinimalSetupJointCalibration:
    """Resolve and independently fit the source EUR/GBP LGM and GBPEUR FX model."""
    request = eur_source_input if isinstance(eur_source_input, MinimalSetupRequest) else None
    if request is not None:
        if gbp_source_input is not None:
            raise ValueError("a resolved request is the complete joint calibration source contract")
        request.validate_source_files()
        eur_root = gbp_root = request
    else:
        if gbp_source_input is None:
            raise ValueError("both raw source roots are required for joint calibration")
        eur_root, gbp_root = Path(eur_source_input), Path(gbp_source_input)
    if model_context is None:
        model_context = resolve_minimal_setup_run_model_context(eur_root)
    else:
        model_context.validate_source_input(eur_root)
    model_context.validate_source_input(gbp_root)
    eur_actual = build_minimal_setup_actual_eur_basket(
        eur_root, through_date=through_date, market_context=market_context,
        model_context=model_context)
    gbp_basket = build_minimal_gbp_swaption_basket(
        gbp_root, market_context=market_context, model_context=model_context)
    fx_targets = build_minimal_setup_eurgbp_fx_vol(
        eur_root, None if request is not None else gbp_root,
        market_context=market_context, model_context=model_context)
    eur_model = resolve_minimal_setup_lgm_calibration(
        eur_root, "EUR", eur_actual.discount.source.day_counter,
        model_context=model_context)
    gbp_model = resolve_minimal_setup_lgm_calibration(
        gbp_root, "GBP", gbp_basket.discount_curve.day_counter,
        model_context=model_context)
    model_input = model_context.model
    simulation_sha = model_context.source_simulation_sha256
    if (eur_actual.discount.reference_date != gbp_basket.discount_curve.reference_date
            or fx_targets.asof != eur_actual.discount.reference_date
            or dict(eur_actual.basket.source_hashes).get("simulation.xml") != simulation_sha
            or dict(gbp_basket.source_hashes).get("simulation.xml") != simulation_sha
            or gbp_model.source_simulation_sha256 != simulation_sha
            or eur_model.source_simulation_sha256 != simulation_sha):
        raise ValueError("joint calibration inputs do not share the pinned model date and simulation")
    eur_raw = fit_minimal_eur_ore_convention(eur_actual, eur_model, max_alpha=max_alpha)
    gbp_raw = fit_minimal_gbp_ore_prorata(gbp_basket, gbp_model, max_alpha=max_alpha)
    eur_basket_fp = sha256(repr((
        tuple(inst.quote for inst in eur_actual.basket.instruments),
        tuple(inst.target_price for inst in eur_actual.basket.instruments))).encode()).hexdigest()
    eur_fit = MinimalSetupSourceLgmFit("EUR", eur_raw.alpha_times, eur_raw.alpha_values,
        eur_raw.market_prices, eur_raw.model_prices, eur_raw.price_residuals,
        eur_raw.model_clock, eur_raw.source_curve_digest, eur_raw.projection_curve_digest,
        eur_raw.source_simulation_sha256, eur_basket_fp,
        eur_raw.model_reference_date, eur_raw.kappa)
    eur_params, gbp_params = eur_fit.params, gbp_raw.params
    cross_asset = model_input.cross_asset
    if (cross_asset.currencies != (eur_fit.currency, gbp_raw.currency)
            or len(cross_asset.fx_models) != 1
            or (cross_asset.fx_models[0].foreign_currency,
                cross_asset.fx_models[0].domestic_currency)
               != (gbp_raw.currency, eur_fit.currency)):
        raise ValueError("resolved ORE IR currency order differs from the two calibration baskets")
    fx_factors = (f"IR:{eur_fit.currency}", f"IR:{gbp_raw.currency}",
                  f"FX:{gbp_raw.currency}{eur_fit.currency}")
    corr = model_context.correlation_for(fx_factors, require_explicit_pairs=True)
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
    # EUR and GBP inputs are independently resolved from selected market roles.
    # FX provenance is partitioned by the raw snapshots used by its two curves;
    # duplicate identities must hash equally.
    fx_engine_refs = tuple((name, digest) for name, digest in fx_targets.source_hashes
                           if name != "gbp_pin_ore.xml")
    fx_pythonore_refs = tuple(("ore.xml", digest) for name, digest in fx_targets.source_hashes
                              if name == "gbp_pin_ore.xml")
    hashes = _merge_namespaced_source_hashes((
        ("eur-calibration", eur_actual.closure.source_hashes),
        ("gbp-calibration", gbp_basket.source_hashes),
        ("eur-calibration", fx_engine_refs),
        ("gbp-calibration", fx_pythonore_refs),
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
        gbp_path_curve, build_minimal_setup_joint_spot(
            request if request is not None else gbp_root,
            market_context=market_context),
        corr, hashes, fingerprint,
        ((eur_fit.currency, eur_fit.model_clock),
         (gbp_raw.currency, gbp_raw.model_clock),
         ("FX", f"{cross_asset.domestic_currency}-domestic {eur_fit.model_clock}")),
        process_clock=model_input.process.day_counter,
        measure=cross_asset.measure)


def build_minimal_setup_joint_spot(
    gbp_source_input: str | Path | MinimalSetupRequest,
    *, market_context: MinimalSetupRunMarketContext | None = None,
) -> float:
    """Return the source EUR-per-GBP spot used by the ORE GBPEUR model."""
    if market_context is not None:
        if not isinstance(gbp_source_input, MinimalSetupRequest):
            raise ValueError("run-scoped MinimalSetup market context requires its resolved request")
        market_context.validate(gbp_source_input)
        closure = market_context.role("fxcalibration").gbp_fx
    else:
        closure = build_minimal_setup_gbp_fx_closure(
            gbp_source_input, market_role_name=(
                "fxcalibration" if isinstance(gbp_source_input, MinimalSetupRequest)
                else "pricing"))
    if not isfinite(closure.gbp_per_eur) or closure.gbp_per_eur <= 0:
        raise ValueError("source GBP-per-EUR spot must be positive")
    return 1.0 / closure.gbp_per_eur
