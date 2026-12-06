"""Reusable calibration over a resolved GBP swaption basket."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from ingot.calibration.lgm import calibrate_lgm, price_swaption_diagnostics
from ingot.calibration.lgm.swaption import source_curve_digest
from ingot.calibration.lgm.types import (
    CalibrationResult, LGMCalibrationSpec, SwaptionInstrument,
)
from ingot.curve_views import ContinuousCurveView
from ingot.simulation.lgm import LGMParams


@dataclass(frozen=True, slots=True)
class GbpSwaptionTarget:
    expiry_tenor: str
    swap_tenor: str
    swap_index: str
    expiry: date
    swap_start: date
    swap_end: date
    fixed_payments: tuple[date, ...]
    floating_payments: tuple[date, ...]
    forward: float
    annuity: float
    normal_volatility: float
    price: float
    independent_price: float


@dataclass(frozen=True, slots=True)
class MinimalGbpSwaptionBasket:
    targets: tuple[GbpSwaptionTarget, ...]
    instruments: tuple[SwaptionInstrument, ...]
    discount_curve: ContinuousCurveView
    projection_curve: ContinuousCurveView
    observation_id: str
    observation: float
    surface: str
    source_hashes: tuple[tuple[str, str], ...]
    discount_role: str = "Yield/GBP/GBP1D"
    projection_role: str = "Yield/GBP/GBP6M"
    model_scope: str = "QuantLib market targets and explicit GBP INGOT conditional-coupon instruments"


@dataclass(frozen=True, slots=True)
class MinimalGbpIngotFit:
    result: CalibrationResult
    repricing_residuals: tuple[float, ...]
    model_scope: str = "INGOT ACT/365F conditional at-par; ORE proRata engine parity excluded"

def fit_minimal_gbp_ingot_lgm(basket: MinimalGbpSwaptionBasket, *, max_alpha: float,
                              quadrature_order: int = 32, bracket_steps: int = 40) -> MinimalGbpIngotFit:
    """Fit only INGOT's conditional GBP model to the resolved market premiums."""
    if (not isinstance(basket, MinimalGbpSwaptionBasket) or len(basket.instruments) != 11
            or len(basket.targets) != 11):
        raise ValueError("resolved eleven-point GBP basket is required")
    if any(inst.convention.profile.currency != "GBP" or inst.convention.coupon_projection != "at_par"
           or inst.convention.floating_frequency != ("3M" if target.swap_index == "GBP-CMS-1Y" else "6M")
           or inst.quote.expiry != target.expiry or abs(inst.target_price - target.price) > 1e-15
           for inst, target in zip(basket.instruments, basket.targets)):
        raise ValueError("GBP instrument currency, projection, or index selection differs")
    asof = basket.instruments[0].asof
    spec = LGMCalibrationSpec(asof, .03, "ACT/365F", source_curve_digest(basket.discount_curve),
        max_alpha=max_alpha, quadrature_order=quadrature_order, bracket_steps=bracket_steps,
        projection_curve_digest=source_curve_digest(basket.projection_curve))
    result = calibrate_lgm(basket.instruments, spec, basket.discount_curve,
                           projection_curve=basket.projection_curve)
    if not result.success:
        raise ArithmeticError(f"INGOT GBP LGM calibration failed: {result.status}")
    params = LGMParams(result.alpha_times, result.alpha_values, (), (result.kappa,),
        model_reference_date=asof, model_day_counter="ACT/365F", provenance="gbp-market-reprice")
    residuals = tuple(price_swaption_diagnostics(inst, asof, basket.discount_curve, params,
        quadrature_order=quadrature_order, projection_curve=basket.projection_curve).price
        - inst.target_price for inst in basket.instruments)
    if max(abs(x) for x in residuals) > 1e-8:
        raise ArithmeticError("independent GBP LGM reprice exceeds 1e-8 unit price")
    return MinimalGbpIngotFit(result, residuals)


for _value in (GbpSwaptionTarget, MinimalGbpSwaptionBasket, MinimalGbpIngotFit,
               fit_minimal_gbp_ingot_lgm):
    _value.__module__ = __name__
