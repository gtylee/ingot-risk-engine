"""CrossCcyLGM effective FX variance, pricing, and volatility bootstrap."""
from __future__ import annotations

from math import exp, isfinite, log, sqrt

import numpy as np

from ingot.calibration.minimal_setup.joint.common import _date_df, _normal_cdf
from ingot.calibration.minimal_setup.joint.types import MinimalSetupSourceFxFit
from ingot.curve_views import ContinuousCurveView
from ingot.market.minimal_setup_fx_vol import MinimalFxTarget
from ingot.simulation.lgm import LGM1F, LGMParams
from ingot.simulation.lgm_coordinates import effective_alpha

def _segments(end: float, eur: LGMParams, gbp: LGMParams,
              sigma_times: tuple[float, ...]) -> tuple[float, ...]:
    return tuple(sorted({0.0, end,
        *(t for p in (eur, gbp) for t in (*p.alpha_times, *p.kappa_times) if 0 < t < end),
        *(t for t in sigma_times if 0 < t < end)}))


def _fx_variance_order(end: float, eur: LGMParams, gbp: LGMParams,
                       sigma_times: tuple[float, ...], sigma_values: tuple[float, ...],
                       correlation: tuple[tuple[float, ...], ...], order: int) -> float:
    corr = np.asarray(correlation, dtype=float)
    if (not isfinite(end) or end <= 0 or len(sigma_values) != len(sigma_times) + 1
            or corr.shape != (3, 3) or not np.isfinite(corr).all()
            or not np.allclose(corr, corr.T, rtol=0, atol=1e-14)
            or not np.allclose(np.diag(corr), 1.0, rtol=0, atol=1e-14)
            or np.linalg.eigvalsh(corr)[0] < -1e-12
            or not all(isfinite(x) for x in (*sigma_times, *sigma_values))
            or any(t <= 0 for t in sigma_times)
            or any(b <= a for a, b in zip(sigma_times, sigma_times[1:]))
            or any(value < 0 for value in sigma_values)):
        raise ValueError("invalid source FX variance inputs")
    if any(p.shift != 0 or p.scaling != 1 or p.kappa_values != (0.03,)
           or p.kappa_times for p in (eur, gbp)):
        raise ValueError("CrossCcyLGM source fit supports only zero shift, unit scaling and constant kappa 0.03")
    rho_e_g, rho_e_x, rho_g_x = corr[0, 1], corr[0, 2], corr[1, 2]
    me, mg = LGM1F(eur), LGM1F(gbp)
    he, hg = me.H(end), mg.H(end)
    total = he * he * me.zeta(end) + hg * hg * mg.zeta(end)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    for left, right in zip(_segments(end, eur, gbp, sigma_times),
                           _segments(end, eur, gbp, sigma_times)[1:]):
        midpoint, half = 0.5 * (left + right), 0.5 * (right - left)
        us = midpoint + half * nodes
        ws = half * weights
        sigma = sigma_values[int(np.searchsorted(sigma_times, midpoint, side="right"))]
        ae = np.asarray([effective_alpha(eur, float(u)) for u in us])
        ag = np.asarray([effective_alpha(gbp, float(u)) for u in us])
        h_e = np.asarray([me.H(float(u)) for u in us])
        h_g = np.asarray([mg.H(float(u)) for u in us])
        rate_terms = (
            -2.0 * he * h_e * ae**2 + h_e**2 * ae**2
            -2.0 * hg * h_g * ag**2 + h_g**2 * ag**2
            -2.0 * (he * hg * ae * ag * rho_e_g
                    - he * h_g * ag * ae * rho_e_g
                    - hg * h_e * ae * ag * rho_e_g
                    + h_e * h_g * ae * ag * rho_e_g)
        )
        fx_cross = 2.0 * sigma * (
            he * ae * rho_e_x - h_e * ae * rho_e_x
            - hg * ag * rho_g_x + h_g * ag * rho_g_x)
        total += float(np.dot(ws, rate_terms + fx_cross + sigma * sigma))
    if not isfinite(total) or total < -1e-12:
        raise ArithmeticError("AnalyticCcLgmFxOptionEngine produced invalid variance")
    return max(total, 0.0)


def cross_cclgm_fx_variance(end: float, eur: LGMParams, gbp: LGMParams,
                            sigma_times: tuple[float, ...], sigma_values: tuple[float, ...],
                            correlation: tuple[tuple[float, ...], ...], *,
                            tolerance: float = 1e-11) -> float:
    """Independent segmented integration of ORE's exact CrossCcyLGM variance."""
    prior = _fx_variance_order(end, eur, gbp, sigma_times, sigma_values,
                               correlation, 32)
    for order in (64, 128, 256):
        current = _fx_variance_order(end, eur, gbp, sigma_times, sigma_values,
                                     correlation, order)
        if abs(current - prior) <= tolerance * max(1.0, abs(current)):
            return current
        prior = current
    raise ArithmeticError("source CrossCcyLGM variance integration did not converge")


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
    if (len(targets) != 6 or not isfinite(max_sigma) or max_sigma <= 0 or bracket_steps < 40
            or correlation != ((1.0, 0.3, 0.0), (0.3, 1.0, 0.0), (0.0, 0.0, 1.0))):
        raise ValueError("pinned six-expiry FX basket, positive bound, and correlation matrix required")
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
        def price(value: float) -> tuple[float, float, float]:
            return _source_fx_price(target, eur, gbp, eur_curve, gbp_curve,
                times[:i], tuple(sigmas + [value]), correlation)
        low, high = price(0.0)[0], price(max_sigma)[0]
        if low > target.target_eur_per_gbp + 1e-10 or high < target.target_eur_per_gbp - 1e-10:
            raise ValueError(f"source CrossCcyLGM sigma root is unbracketed at {target.tenor}")
        left, right = 0.0, max_sigma
        for _ in range(bracket_steps):
            middle = 0.5 * (left + right)
            if price(middle)[0] < target.target_eur_per_gbp:
                left = middle
            else:
                right = middle
        sigmas.append(0.5 * (left + right))
        fitted = _source_fx_price(target, eur, gbp, eur_curve, gbp_curve,
            times[:i], tuple(sigmas), correlation)
        prices.append(fitted[0])
        variances.append(fitted[1])
        forwards.append(fitted[2])
        strikes.append(target.strike_atmf)
        option_types.append("Call" if target.strike_atmf >= target.helper_forward else "Put")
        discounts.append(_date_df(eur_curve, target.expiry))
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
