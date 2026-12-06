"""CrossCcyLGM effective FX variance, pricing, and volatility bootstrap."""
from __future__ import annotations

from math import exp, isfinite, log, sqrt

import numpy as np

from ingot.calibration.minimal_setup.joint.common import _date_df, _normal_cdf
from ingot.calibration.minimal_setup.joint.types import MinimalSetupSourceFxFit
from ingot.curve_views import ContinuousCurveView
from ingot.market.minimal_setup_fx_vol import MinimalFxTarget
from ingot.simulation.cross_asset_lgm import (
    CrossAssetLgmSpec, FxLgmFactor, FxVarianceCoefficients,
    cross_asset_fx_variance, cross_asset_fx_variance_coefficients,
)
from ingot.simulation.lgm import LGMParams


def cross_cclgm_fx_variance(end: float, eur: LGMParams, gbp: LGMParams,
                            sigma_times: tuple[float, ...], sigma_values: tuple[float, ...],
                            correlation: tuple[tuple[float, ...], ...], *,
                            tolerance: float = 1e-11) -> float:
    """Bind the pinned EUR/GBP names to the reusable ordered FX variance kernel."""
    if not isfinite(tolerance) or tolerance <= 0:
        raise ValueError("FX variance tolerance must be finite and positive")
    model = CrossAssetLgmSpec("EUR", ("EUR", "GBP"),
        (("EUR", eur), ("GBP", gbp)), (),
        (FxLgmFactor("GBP", "EUR", sigma_times, sigma_values),),
        correlation, "LGM", "Actual/Actual (ISDA)")
    return cross_asset_fx_variance(model, end)


def cross_cclgm_fx_variance_coefficients(
    end: float,
    eur: LGMParams,
    gbp: LGMParams,
    sigma_times: tuple[float, ...],
    correlation: tuple[tuple[float, ...], ...],
) -> FxVarianceCoefficients:
    """Bind the EUR/GBP convention to the sigma-independent variance terms."""
    model = CrossAssetLgmSpec("EUR", ("EUR", "GBP"),
        (("EUR", eur), ("GBP", gbp)), (),
        (FxLgmFactor("GBP", "EUR", sigma_times,
            tuple(0.0 for _ in range(len(sigma_times) + 1))),),
        correlation, "LGM", "Actual/Actual (ISDA)")
    return cross_asset_fx_variance_coefficients(model, end)


def _black_price(call: bool, strike: float, forward: float, variance: float,
                 discount: float) -> float:
    if any(not isfinite(x) for x in (strike, forward, variance, discount)) or min(strike, forward, discount) <= 0 or variance < 0:
        raise ValueError("invalid source FX Black inputs")
    if variance <= 1e-24:
        return discount * max((1.0 if call else -1.0) * (forward - strike), 0.0)
    std = sqrt(variance)
    d1 = (log(forward / strike) + 0.5 * variance) / std
    d2 = d1 - std
    sign = 1.0 if call else -1.0
    return discount * sign * (forward * _normal_cdf(sign * d1)
                               - strike * _normal_cdf(sign * d2))


def _source_fx_price(target: MinimalFxTarget, eur: LGMParams, gbp: LGMParams,
                     eur_curve: ContinuousCurveView, gbp_curve: ContinuousCurveView,
                     sigma_times: tuple[float, ...], sigma_values: tuple[float, ...],
                     correlation: tuple[tuple[float, ...], ...]) -> tuple[float, float, float]:
    # FxEqOptionHelper supplies the market value using its currency-time
    # forward; AnalyticCcLgmFxOptionEngine prices with dated curve values.
    expiry = target.eur_time
    variance = cross_cclgm_fx_variance(expiry, eur, gbp, sigma_times,
        sigma_values, correlation)
    discount = _date_df(eur_curve, target.expiry)
    forward = target.gbpeur_spot * _date_df(gbp_curve, target.expiry) / discount
    call = target.strike_atmf >= target.helper_forward
    price = _black_price(call, target.strike_atmf, forward, variance, discount)
    return price, variance, forward


def _fit_source_fx(targets: tuple[MinimalFxTarget, ...], eur: LGMParams, gbp: LGMParams,
                   eur_curve: ContinuousCurveView, gbp_curve: ContinuousCurveView,
                   correlation: tuple[tuple[float, ...], ...], *, max_sigma: float,
                   bracket_steps: int = 64) -> MinimalSetupSourceFxFit:
    corr = np.asarray(correlation, dtype=float)
    if (len(targets) != 6 or not isfinite(max_sigma) or max_sigma <= 0 or bracket_steps < 40
            or corr.shape != (3, 3) or not np.isfinite(corr).all()
            or not np.allclose(corr, corr.T, rtol=0, atol=1e-13)
            or not np.allclose(np.diag(corr), 1.0, rtol=0, atol=1e-13)
            or np.linalg.eigvalsh(corr)[0] < -1e-12):
        raise ValueError("pinned six-expiry FX basket, positive bound, and valid configured correlation required")
    times = tuple(float(target.eur_time) for target in targets)
    if any(not isfinite(t) or t <= 0 for t in times) or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("source FX helper expiry times must be positive and increasing")
    if any(not all(isfinite(value) for value in (
            target.gbpeur_spot, target.target_eur_per_gbp, target.date_forward,
            target.helper_forward, target.strike_atmf, target.quoted_vol, target.eur_time))
            or any(value <= 0 for value in (target.gbpeur_spot,
                target.target_eur_per_gbp, target.date_forward, target.helper_forward,
                target.strike_atmf, target.quoted_vol, target.eur_time))
            for target in targets):
        raise ValueError("source FX option target fields must be finite and positive")
    sigmas: list[float] = []
    variances: list[float] = []
    prices: list[float] = []
    forwards: list[float] = []
    strikes: list[float] = []
    option_types: list[str] = []
    discounts: list[float] = []
    for i, target in enumerate(targets):
        # Sigma bucket i covers [expiry(i-1), expiry(i)]. Earlier buckets are
        # held fixed, which is the source Bootstrap + Piecewise construction.
        variance_terms = cross_cclgm_fx_variance_coefficients(
            target.eur_time, eur, gbp, times[:i], correlation)
        domestic_discount = _date_df(eur_curve, target.expiry)
        forward = target.gbpeur_spot * _date_df(gbp_curve, target.expiry) / domestic_discount
        call = target.strike_atmf >= target.helper_forward

        def price(value: float) -> float:
            variance = variance_terms.evaluate(tuple(sigmas + [value]))
            return _black_price(call, target.strike_atmf, forward,
                variance, domestic_discount)

        low, high = price(0.0), price(max_sigma)
        if low > target.target_eur_per_gbp + 1e-10 or high < target.target_eur_per_gbp - 1e-10:
            raise ValueError(f"source CrossCcyLGM sigma root is unbracketed at {target.tenor}")
        left, right = 0.0, max_sigma
        for _ in range(bracket_steps):
            middle = 0.5 * (left + right)
            if price(middle) < target.target_eur_per_gbp:
                left = middle
            else:
                right = middle
        sigmas.append(0.5 * (left + right))
        fitted_variance = variance_terms.evaluate(tuple(sigmas))
        prices.append(_black_price(call, target.strike_atmf, forward,
            fitted_variance, domestic_discount))
        variances.append(fitted_variance)
        forwards.append(forward)
        strikes.append(target.strike_atmf)
        option_types.append("Call" if target.strike_atmf >= target.helper_forward else "Put")
        discounts.append(domestic_discount)
    residuals = tuple(price - target.target_eur_per_gbp
                      for price, target in zip(prices, targets))
    if (not all(isfinite(x) for x in (*sigmas, *variances, *prices, *residuals, *forwards))
            or max(map(abs, residuals)) > 1e-8):
        raise ArithmeticError("source CrossCcyLGM FX basket price residual exceeds 1e-8")
    return MinimalSetupSourceFxFit(times[:-1], tuple(sigmas),
        tuple(target.expiry for target in targets), tuple(variances),
        tuple(target.target_eur_per_gbp for target in targets), tuple(prices), residuals,
        tuple(target.helper_forward for target in targets),
        tuple(target.date_forward for target in targets), tuple(forwards),
        tuple(strikes), tuple(option_types), tuple(discounts),
        eur.model_day_counter or "", gbp.model_day_counter or "", "Actual/Actual (ISDA)",
        correlation, ())
