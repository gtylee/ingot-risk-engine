"""Source-convention EUR/GBP LGM and GBPEUR cross-currency calibration.

This module evaluates only raw, source-resolved MinimalSetup inputs. It does
not load PythonORE at runtime or read any historical model output. EUR and GBP
swaptions follow the pinned ORE pro-rata spread mapping; FX targets follow the
AnalyticCcLgmFxOptionEngine effective-variance formula.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from hashlib import sha256
from math import erf, exp, isfinite, log, sqrt
from pathlib import Path

import numpy as np

from ingot.calibration.minimal_setup_ore_prorata import (
    fit_minimal_eur_ore_convention,
)
from ingot.calibration.minimal_setup_gbp import (
    MinimalGbpSwaptionBasket,
    build_minimal_gbp_swaption_basket,
)
from ingot.calibration.swaption import source_curve_digest
from ingot.curve_views import ContinuousCurveView
from ingot.market.minimal_setup import (
    MinimalSetupActualCurveBasket,
    build_minimal_setup_actual_eur_basket,
)
from ingot.market.minimal_setup_fx_vol import (
    MinimalFxTarget,
    MinimalFxVolClosure,
    build_minimal_setup_eurgbp_fx_vol,
)
from ingot.simulation.lgm import LGM1F, LGMParams
from ingot.simulation.lgm_coordinates import effective_alpha


_SOURCE_SIMULATION_SHA256 = "da10df8fa5f86244f66a327039f04db61d67e9bea7a9281869a9e48cff13e03c"
_CURRENCIES = ("EUR", "GBP")
_RHO_EUR_GBP = 0.3


def _valid_namespaced_source_hashes(
    source_hashes: tuple[tuple[str, str], ...], *, allow_empty: bool = False
) -> bool:
    names = tuple(name for name, _ in source_hashes)
    return ((allow_empty or bool(names))
            and len(names) == len(set(names))
            and all("/" in name and name.split("/", 1)[0] and name.split("/", 1)[1]
                    and len(digest) == 64
                    and all(char in "0123456789abcdef" for char in digest)
                    for name, digest in source_hashes))


def _merge_namespaced_source_hashes(
    sources: tuple[tuple[str, tuple[tuple[str, str], ...]], ...],
) -> tuple[tuple[str, str], ...]:
    """Merge source lists without losing the input-root identity of each file."""
    merged: dict[str, str] = {}
    for namespace, hashes in sources:
        names = tuple(name for name, _ in hashes)
        if len(names) != len(set(names)):
            raise ValueError(f"duplicate source identities under {namespace}")
        for name, digest in hashes:
            if (not namespace or "/" in namespace or not name or "/" in name
                    or len(digest) != 64
                    or any(char not in "0123456789abcdef" for char in digest)):
                raise ValueError("invalid namespaced source identity or SHA-256 digest")
            identity = f"{namespace}/{name}"
            previous = merged.get(identity)
            if previous is not None and previous != digest:
                raise ValueError(f"conflicting hashes for source identity {identity}")
            merged[identity] = digest
    result = tuple(sorted(merged.items()))
    if not _valid_namespaced_source_hashes(result):
        raise ValueError("source identities must be unique and namespaced")
    return result


@dataclass(frozen=True, slots=True)
class MinimalSetupSourceLgmFit:
    currency: str
    alpha_times: tuple[float, ...]
    alpha_values: tuple[float, ...]
    market_prices: tuple[float, ...]
    model_prices: tuple[float, ...]
    price_residuals: tuple[float, ...]
    model_clock: str
    source_curve_digest: str
    projection_curve_digest: str
    source_simulation_sha256: str
    basket_fingerprint: str
    status: str = "converged"

    def __post_init__(self):
        if (self.currency not in _CURRENCIES or self.status != "converged"
                or self.model_clock != ("ACT/360" if self.currency == "EUR" else "ACT/365F")
                or len(self.alpha_values) != len(self.market_prices)
                or len(self.alpha_times) + 1 != len(self.alpha_values)
                or len(self.model_prices) != len(self.market_prices)
                or len(self.price_residuals) != len(self.market_prices)
                or not all(isfinite(x) and x >= 0 for x in self.alpha_values)
                or any(not isfinite(x) for x in (*self.alpha_times, *self.market_prices,
                                                  *self.model_prices, *self.price_residuals))
                or any(x <= 0 for x in self.alpha_times)
                or any(b <= a for a, b in zip(self.alpha_times, self.alpha_times[1:]))
                or any(x < 0 for x in self.market_prices)
                or not all((self.source_curve_digest, self.projection_curve_digest,
                            self.source_simulation_sha256, self.basket_fingerprint))
                or max((abs(x) for x in self.price_residuals), default=float("inf")) > 1e-8):
            raise ValueError("invalid or unsuccessful source LGM fit")

    @property
    def params(self) -> LGMParams:
        digest = sha256(repr((self.currency, self.alpha_times, self.alpha_values,
                              self.model_clock, self.source_curve_digest,
                              self.projection_curve_digest, self.source_simulation_sha256,
                              self.basket_fingerprint)).encode()).hexdigest()
        return LGMParams(self.alpha_times, self.alpha_values, (), (0.03,),
            model_reference_date=date(2016, 2, 5), model_day_counter=self.model_clock,
            provenance=f"ore-minimalsetup-lgm:v1;ccy={self.currency};fit={digest}")


@dataclass(frozen=True, slots=True)
class MinimalSetupSourceFxFit:
    sigma_times: tuple[float, ...]
    sigma_values: tuple[float, ...]
    expiries: tuple[date, ...]
    model_variances: tuple[float, ...]
    market_prices: tuple[float, ...]
    model_prices: tuple[float, ...]
    price_residuals: tuple[float, ...]
    target_forwards: tuple[float, ...]
    date_forwards: tuple[float, ...]
    model_forwards: tuple[float, ...]
    strikes: tuple[float, ...]
    option_types: tuple[str, ...]
    domestic_discounts: tuple[float, ...]
    eur_model_clock: str
    gbp_model_clock: str
    process_clock: str
    correlation: tuple[tuple[float, ...], ...]
    source_hashes: tuple[tuple[str, str], ...]
    status: str = "converged"
    scope: str = "pinned CrossCcyLGM bootstrap and AnalyticCcLgmFxOptionEngine variance; no native run"

    def __post_init__(self):
        if (self.status != "converged" or len(self.sigma_values) != len(self.expiries)
                or not self.expiries
                or len(self.sigma_times) + 1 != len(self.sigma_values)
                or any(len(values) != len(self.expiries) for values in (
                    self.model_variances, self.market_prices, self.model_prices,
                    self.price_residuals, self.target_forwards, self.date_forwards,
                    self.model_forwards, self.strikes, self.domestic_discounts))
                or any(not isfinite(x) or x < 0 for x in self.sigma_values)
                or any(not isfinite(x) for values in (self.sigma_times, self.model_variances,
                    self.market_prices, self.model_prices, self.price_residuals,
                    self.target_forwards, self.date_forwards, self.model_forwards,
                    self.strikes, self.domestic_discounts)
                       for x in values)
                or len(self.option_types) != len(self.expiries)
                or any(value not in {"Call", "Put"} for value in self.option_types)
                or any(value <= 0 for value in (*self.market_prices, *self.target_forwards,
                    *self.date_forwards, *self.model_forwards, *self.strikes,
                    *self.domestic_discounts))
                or any(value < 0 for value in self.model_variances)
                or any(value <= 0 for value in self.sigma_times)
                or any(b <= a for a, b in zip(self.sigma_times, self.sigma_times[1:]))
                or not _valid_namespaced_source_hashes(self.source_hashes, allow_empty=True)
                or max((abs(x) for x in self.price_residuals), default=float("inf")) > 1e-8):
            raise ValueError("invalid or unsuccessful source FX fit or source identities")


@dataclass(frozen=True, slots=True)
class MinimalSetupJointCalibration:
    eur_fit: MinimalSetupSourceLgmFit
    gbp_fit: MinimalSetupSourceLgmFit
    fx_fit: MinimalSetupSourceFxFit
    eur_params: LGMParams
    gbp_params: LGMParams
    eur_curve: ContinuousCurveView
    gbp_curve: ContinuousCurveView
    gbpeur_spot: float
    model_correlation: tuple[tuple[float, ...], ...]
    source_hashes: tuple[tuple[str, str], ...]
    fit_fingerprint: str
    calibration_source_clock: tuple[tuple[str, str], ...]
    process_clock: str = "Actual/Actual (ISDA)"
    measure: str = "LGM"

    def __post_init__(self):
        if (self.eur_fit.currency != "EUR" or self.gbp_fit.currency != "GBP"
                or self.eur_params != self.eur_fit.params or self.gbp_params != self.gbp_fit.params
                or self.gbpeur_spot <= 0 or not isfinite(self.gbpeur_spot)
                or self.fx_fit.process_clock != self.process_clock
                or self.fx_fit.eur_model_clock != "ACT/360"
                or self.fx_fit.gbp_model_clock != "ACT/365F"
                or self.process_clock != "Actual/Actual (ISDA)"
                or self.measure != "LGM"
                or not _valid_namespaced_source_hashes(self.source_hashes)
                or self.fx_fit.source_hashes != self.source_hashes
                or self.eur_curve.day_counter != "ACT/360"
                or self.gbp_curve.day_counter != "ACT/365F"
                or self.eur_curve.reference_date != self.gbp_curve.reference_date
                or self.eur_fit.source_simulation_sha256 != _SOURCE_SIMULATION_SHA256
                or self.gbp_fit.source_simulation_sha256 != _SOURCE_SIMULATION_SHA256
                or dict(self.source_hashes).get("engine/simulation.xml") != _SOURCE_SIMULATION_SHA256
                or dict(self.source_hashes).get("pythonore-pin/simulation.xml") != _SOURCE_SIMULATION_SHA256
                or dict(self.fx_fit.source_hashes).get("engine/simulation.xml") != _SOURCE_SIMULATION_SHA256
                or self.eur_fit.model_clock != "ACT/360"
                or self.gbp_fit.model_clock != "ACT/365F"
                or self.calibration_source_clock != (
                    ("EUR", "ACT/360"), ("GBP", "ACT/365F"),
                    ("FX", "EUR-domestic ACT/360"))
                or self.model_correlation != ((1.0, 0.3, 0.0),
                    (0.3, 1.0, 0.0), (0.0, 0.0, 1.0))
                or len(self.fit_fingerprint) != 64):
            raise ValueError("joint calibration currencies, clocks, curves, fit status, or source identities differ")


def _time(day: date, asof: date, clock: str) -> float:
    denominator = 360.0 if clock == "ACT/360" else 365.0
    if clock not in {"ACT/360", "ACT/365F"}:
        raise ValueError(f"unsupported source LGM calibration clock {clock}")
    return (day - asof).days / denominator


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def _date_df(curve: ContinuousCurveView, day: date) -> float:
    value = float(curve.discount_date(day))
    if not isfinite(value) or value <= 0:
        raise ValueError("source curve produced a non-positive dated discount")
    return value


def _pro_rata_data(inst, discount: ContinuousCurveView,
                   projection: ContinuousCurveView) -> tuple[float, tuple[float, ...],
                                                              tuple[float, ...], float, int]:
    expected_currency = inst.convention.currency
    allowed = {
        "EUR": ("ACT/360", "1Y", "6M", "ACT/360"),
        "GBP": ("ACT/365F", "6M", "3M", "ACT/365F"),
    }
    if expected_currency not in allowed:
        raise ValueError("only source EUR and GBP swaption conventions are supported")
    model_clock, fixed_freq, _, _ = allowed[expected_currency]
    if (inst.convention.model_day_count != model_clock
            or inst.convention.fixed_frequency != fixed_freq
            or inst.convention.coupon_projection != "at_par"
            or inst.convention.settlement != "physical"
            or inst.source_curve_digest != source_curve_digest(discount)
            or inst.projection_curve_digest != source_curve_digest(projection)
            or inst.asof != discount.reference_date or inst.asof != projection.reference_date):
        raise ValueError(f"{expected_currency} ORE proRata instrument/curve binding differs")
    if (any(abs(_date_df(discount, day) - value) > 1e-13
            for day, value in zip(inst.curve_dates, inst.curve_discounts))
            or any(abs(_date_df(projection, day) - value) > 1e-13
                   for day, value in zip(inst.curve_dates, inst.projection_discounts))):
        raise ValueError("dated source curves differ from the resolved calibration instrument")
    fixed_count = len(inst.schedule.payment_dates)
    floating = inst.floating_schedule
    ratio = int(len(floating) / fixed_count + 0.5)
    if ratio < 1 or len(floating) != ratio * fixed_count:
        raise ValueError("ORE proRata requires a constant integer floating/fixed coupon ratio")
    settlement = _date_df(discount, floating[0].accrual_start)
    fixed_dfs = tuple(_date_df(discount, day) for day in inst.schedule.payment_dates)
    corrections = [0.0] * fixed_count
    correction_at_settlement = 0.0
    index = 0
    for j in range(fixed_count):
        previous = current = 0.0
        for rr in range(ratio):
            coupon = floating[index]
            index += 1
            amount = (_date_df(projection, coupon.value_date)
                      / _date_df(projection, coupon.index_maturity_date) - 1.0
                      + coupon.spread * coupon.coupon_accrual)
            flat = (_date_df(discount, coupon.accrual_start)
                    / _date_df(discount, coupon.accrual_end) - 1.0)
            delta = (amount - flat) * _date_df(discount, coupon.payment_date)
            lambda_next = (rr + 1.0) / ratio
            previous += (1.0 - lambda_next) * delta
            current += lambda_next * delta
        if j:
            corrections[j - 1] += previous / fixed_dfs[j - 1]
        else:
            correction_at_settlement += previous / settlement
        corrections[j] += current / fixed_dfs[j]
    return settlement, fixed_dfs, tuple(corrections), correction_at_settlement, ratio


def _price_ore_prorata(inst, cashflow_data, alpha_times: tuple[float, ...],
                       alpha_values: tuple[float, ...]) -> float:
    settlement, fixed_dfs, corrections, settlement_corr, _ = cashflow_data
    asof, clock = inst.asof, inst.convention.model_day_count
    model = LGM1F(LGMParams(alpha_times, alpha_values, (), (0.03,),
        model_reference_date=asof, model_day_counter=clock,
        provenance="ore-minimalsetup-prorata-price"))
    expiry = _time(inst.quote.expiry, asof, clock)
    zeta = model.zeta(expiry)
    h0 = model.H(_time(inst.floating_schedule[0].accrual_start, asof, clock))
    hs = tuple(model.H(_time(day, asof, clock)) - h0
               for day in inst.schedule.payment_dates)
    coeffs = tuple((inst.quote.strike * accrual - correction) * discount
                   for accrual, correction, discount in zip(
                       inst.schedule.accrual_fractions, corrections, fixed_dfs))
    coeffs = coeffs[:-1] + (coeffs[-1] + fixed_dfs[-1],)
    constant = (1.0 + settlement_corr) * settlement
    if any(c <= 0 or not isfinite(c) for c in coeffs) or constant <= 0:
        raise ArithmeticError("ORE proRata reduction has invalid bond coefficients")
    direction = -1.0 if inst.quote.payer else 1.0
    if zeta <= 1e-24:
        return max(direction * (sum(coeffs) - constant), 0.0)

    def signed_value(y: float) -> float:
        return sum(c * exp(-h * y - 0.5 * h * h * zeta)
                   for c, h in zip(coeffs, hs)) - constant

    width = max(0.1, 10.0 * sqrt(zeta))
    left, right = -width, width
    for _ in range(24):
        if signed_value(left) > 0 > signed_value(right):
            break
        left *= 2.0
        right *= 2.0
    else:
        raise ArithmeticError("ORE proRata exercise boundary is unbracketed")
    for _ in range(96):
        middle = 0.5 * (left + right)
        if signed_value(middle) > 0:
            left = middle
        else:
            right = middle
    root = 0.5 * (left + right)
    scale = sqrt(zeta)
    if inst.quote.payer:
        price = (constant * _normal_cdf(-root / scale)
                 - sum(c * _normal_cdf(-(root + h * zeta) / scale)
                       for c, h in zip(coeffs, hs)))
    else:
        price = (sum(c * _normal_cdf((root + h * zeta) / scale)
                     for c, h in zip(coeffs, hs))
                 - constant * _normal_cdf(root / scale))
    if not isfinite(price) or price < -1e-12:
        raise ArithmeticError("invalid ORE proRata swaption price")
    return max(price, 0.0)


def fit_minimal_gbp_ore_prorata(basket: MinimalGbpSwaptionBasket, *, max_alpha: float,
                                bracket_steps: int = 64) -> MinimalSetupSourceLgmFit:
    """Bootstrap GBP LGM alphas from its 11 raw normal-vol helper premiums."""
    if (not isinstance(basket, MinimalGbpSwaptionBasket) or len(basket.targets) != 11
            or len(basket.instruments) != 11 or not isfinite(max_alpha) or max_alpha <= 0
            or bracket_steps < 40):
        raise ValueError("resolved eleven-point GBP basket and positive alpha bracket required")
    cashflows = tuple(_pro_rata_data(inst, basket.discount_curve, basket.projection_curve)
                      for inst in basket.instruments)
    targets = basket.targets
    for inst, target in zip(basket.instruments, targets):
        if (inst.convention.currency != "GBP" or inst.quote.expiry != target.expiry
                or inst.convention.floating_frequency != ("3M" if target.swap_index == "GBP-CMS-1Y" else "6M")
                or abs(inst.target_price - target.price) > 1e-14):
            raise ValueError("GBP target index tenor, expiry, or market price differs from basket")
    times = tuple(_time(inst.quote.expiry, inst.asof, "ACT/365F") for inst in basket.instruments)
    if any(t <= 0 for t in times) or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("GBP source expiry times must be positive and increasing")
    values: list[float] = []
    for i, (inst, data) in enumerate(zip(basket.instruments, cashflows)):
        def model_price(alpha: float) -> float:
            return _price_ore_prorata(inst, data, times[:i], tuple(values + [alpha]))
        low, high = model_price(0.0), model_price(max_alpha)
        if low > inst.target_price + 1e-10 or high < inst.target_price - 1e-10:
            raise ValueError(f"GBP ORE proRata alpha root unbracketed at {inst.quote.quote_id}")
        left, right = 0.0, max_alpha
        for _ in range(bracket_steps):
            middle = 0.5 * (left + right)
            if model_price(middle) < inst.target_price:
                left = middle
            else:
                right = middle
        values.append(0.5 * (left + right))
    alpha_times = times[:-1]
    prices = tuple(_price_ore_prorata(inst, data, alpha_times, tuple(values))
                   for inst, data in zip(basket.instruments, cashflows))
    residuals = tuple(price - inst.target_price for price, inst in zip(prices, basket.instruments))
    if not all(isfinite(x) for x in (*values, *prices, *residuals)) or max(map(abs, residuals)) > 1e-8:
        raise ArithmeticError("GBP source proRata calibration price residual exceeds 1e-8")
    simulation_sha = dict(basket.source_hashes).get("simulation.xml")
    if simulation_sha != _SOURCE_SIMULATION_SHA256:
        raise ValueError("GBP basket is not bound to the pinned MinimalSetup simulation configuration")
    basket_fp = sha256(repr((tuple(inst.quote for inst in basket.instruments),
        tuple(inst.curve_discounts for inst in basket.instruments),
        tuple(inst.projection_discounts for inst in basket.instruments),
        tuple(inst.target_price for inst in basket.instruments))).encode()).hexdigest()
    return MinimalSetupSourceLgmFit("GBP", alpha_times, tuple(values),
        tuple(inst.target_price for inst in basket.instruments), prices, residuals,
        "ACT/365F", source_curve_digest(basket.discount_curve),
        source_curve_digest(basket.projection_curve), simulation_sha, basket_fp)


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
