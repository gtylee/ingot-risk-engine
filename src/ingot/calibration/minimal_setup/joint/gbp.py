"""GBP source fit assembly over the reusable LGM proRata kernel."""
from __future__ import annotations

from hashlib import sha256
from math import isfinite

from ingot.calibration.lgm.config import LgmCalibrationConfiguration
from ingot.calibration.lgm.pro_rata import fit_pro_rata_lgm
from ingot.calibration.lgm.swaption import source_curve_digest
from ingot.calibration.minimal_setup.gbp import MinimalGbpSwaptionBasket
from ingot.calibration.minimal_setup.joint.types import MinimalSetupSourceLgmFit


def fit_minimal_gbp_ore_prorata(
    basket: MinimalGbpSwaptionBasket,
    model_configuration: LgmCalibrationConfiguration, *,
    max_alpha: float,
    bracket_steps: int = 64,
) -> MinimalSetupSourceLgmFit:
    """Bootstrap source GBP LGM alphas through the shared proRata kernel."""
    if (not isinstance(basket, MinimalGbpSwaptionBasket)
            or not isinstance(model_configuration, LgmCalibrationConfiguration)
            or len(basket.targets) != 11 or len(basket.instruments) != 11
            or not isfinite(max_alpha) or max_alpha <= 0 or bracket_steps < 40):
        raise ValueError("resolved eleven-point GBP basket and positive alpha bracket required")
    if (model_configuration.currency != "GBP"
            or model_configuration.float_spread_mapping != "proRata"
            or model_configuration.model_day_counter != basket.discount_curve.day_counter
            or model_configuration.model_day_counter != basket.projection_curve.day_counter
            or dict(basket.source_hashes).get("simulation.xml")
                != model_configuration.source_simulation_sha256):
        raise ValueError("GBP model configuration, curves, or source simulation differs")
    for inst, target in zip(basket.instruments, basket.targets):
        expected_float_tenor = "3M" if target.swap_index == "GBP-CMS-1Y" else "6M"
        if (inst.convention.profile.currency != model_configuration.currency
                or inst.quote.expiry != target.expiry
                or inst.convention.floating_frequency != expected_float_tenor
                or abs(inst.target_price - target.price) > 1e-14):
            raise ValueError("GBP target index tenor, expiry, or market price differs from basket")
    fitted = fit_pro_rata_lgm(basket.instruments, basket.discount_curve,
        basket.projection_curve, model_clock=model_configuration.model_day_counter,
        kappa=model_configuration.kappa, max_alpha=max_alpha,
        bracket_steps=bracket_steps)
    basket_fingerprint = sha256(repr((
        tuple(inst.quote for inst in basket.instruments),
        tuple(inst.curve_discounts for inst in basket.instruments),
        tuple(inst.projection_discounts for inst in basket.instruments),
        fitted.market_prices)).encode()).hexdigest()
    return MinimalSetupSourceLgmFit(model_configuration.currency,
        fitted.alpha_times, fitted.alpha_values, fitted.market_prices,
        fitted.model_prices, fitted.price_residuals, fitted.model_clock,
        source_curve_digest(basket.discount_curve),
        source_curve_digest(basket.projection_curve),
        model_configuration.source_simulation_sha256, basket_fingerprint,
        basket.instruments[0].asof, model_configuration.kappa)


__all__ = ["fit_minimal_gbp_ore_prorata"]
