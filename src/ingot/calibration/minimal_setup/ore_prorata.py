"""MinimalSetup EUR calibration assembly over the reusable ORE proRata kernel."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from typing import Protocol

from ingot.calibration.lgm.config import LgmCalibrationConfiguration
from ingot.calibration.lgm.pro_rata_fit import fit_pro_rata_lgm
from ingot.calibration.lgm.swaption import source_curve_digest
from ingot.calibration.lgm.types import SwaptionInstrument


class _ResolvedEurBasket(Protocol):
    instruments: tuple[SwaptionInstrument, ...]
    source_hashes: tuple[tuple[str, str], ...]


class _ResolvedEurCurves(Protocol):
    basket: _ResolvedEurBasket
    discount: object
    projection: object


@dataclass(frozen=True, slots=True)
class MinimalEurOreConventionFit:
    alpha_times: tuple[float, ...]
    alpha_values: tuple[float, ...]
    market_prices: tuple[float, ...]
    model_prices: tuple[float, ...]
    price_residuals: tuple[float, ...]
    model_clock: str
    float_spread_mapping: str
    source_curve_digest: str
    projection_curve_digest: str
    source_simulation_sha256: str
    model_reference_date: date
    kappa: float
    model_scope: str = "pinned ORE proRata payoff with explicit source clocks; no native engine run"


def fit_minimal_eur_ore_convention(actual: _ResolvedEurCurves,
                                   model_configuration: LgmCalibrationConfiguration, *,
                                   max_alpha: float,
                                   bracket_steps: int = 48) -> MinimalEurOreConventionFit:
    """Fit the resolved MinimalSetup basket using shared ORE proRata maths."""
    if (not hasattr(actual, "basket") or not hasattr(actual, "discount")
            or not hasattr(actual, "projection")
            or not hasattr(actual.basket, "instruments")
            or not hasattr(actual.basket, "source_hashes")):
        raise TypeError("resolved EUR calibration inputs required")
    if not isinstance(model_configuration, LgmCalibrationConfiguration):
        raise TypeError("resolved typed LGM calibration configuration required")
    if (model_configuration.currency != "EUR"
            or model_configuration.float_spread_mapping != "proRata"
            or not isfinite(max_alpha) or max_alpha <= 0 or bracket_steps < 32):
        raise ValueError("MinimalSetup EUR proRata configuration and positive solver bounds required")
    source_hash = dict(actual.basket.source_hashes).get("simulation.xml")
    if source_hash != model_configuration.source_simulation_sha256:
        raise ValueError("resolved EUR model input differs from the source basket simulation")
    if (actual.discount.source.day_counter != model_configuration.model_day_counter
            or actual.projection.source.day_counter != model_configuration.model_day_counter):
        raise ValueError("EUR model clock differs from its configured discount/projection curves")
    instruments = actual.basket.instruments
    if len(instruments) != len(model_configuration.calibration_expiries):
        raise ValueError("EUR source basket differs from configured calibration swaption count")
    fitted = fit_pro_rata_lgm(instruments, actual.discount, actual.projection,
        model_clock=model_configuration.model_day_counter,
        kappa=model_configuration.kappa, max_alpha=max_alpha,
        bracket_steps=bracket_steps)
    return MinimalEurOreConventionFit(fitted.alpha_times, fitted.alpha_values,
        fitted.market_prices, fitted.model_prices, fitted.price_residuals,
        fitted.model_clock, model_configuration.float_spread_mapping,
        source_curve_digest(actual.discount), source_curve_digest(actual.projection),
        model_configuration.source_simulation_sha256,
        actual.discount.reference_date, model_configuration.kappa)


__all__ = ["MinimalEurOreConventionFit", "fit_minimal_eur_ore_convention"]
