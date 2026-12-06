"""Ordered multi-currency LGM/FX transition moments under the LGM measure.

The kernel accepts currency, FX orientation, curve clocks, process clock,
measure and factor order as explicit data. Its exact-discretization formulas
follow the pinned ORE ``CrossAssetStateProcess``/``fx_expectation_1`` path;
the integration boundaries split at every rate and FX volatility knot.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, log
from typing import Protocol

import numpy as np

from .gaussian_integrals import psd_factor
from .lgm import LGM1F, LGMParams
from .lgm_coordinates import effective_alpha


class _DiscountCurve(Protocol):
    reference_date: object
    day_counter: str
    horizon: float

    def discount(self, time: float) -> float: ...


@dataclass(frozen=True, slots=True)
class FxLgmFactor:
    """FX volatility and quote-per-base orientation for one currency pair."""

    base_currency: str
    quote_currency: str
    sigma_times: tuple[float, ...]
    sigma_values: tuple[float, ...]

    def __post_init__(self) -> None:
        times = tuple(float(t) for t in self.sigma_times)
        values = tuple(float(v) for v in self.sigma_values)
        if (not self.base_currency or not self.quote_currency
                or self.base_currency == self.quote_currency
                or len(values) != len(times) + 1
                or not all(isfinite(x) for x in (*times, *values))
                or any(t <= 0 for t in times)
                or any(b <= a for a, b in zip(times, times[1:]))
                or any(value < 0 for value in values)):
            raise ValueError("invalid explicit LGM FX pair orientation or volatility")
        object.__setattr__(self, "base_currency", self.base_currency.upper())
        object.__setattr__(self, "quote_currency", self.quote_currency.upper())
        object.__setattr__(self, "sigma_times", times)
        object.__setattr__(self, "sigma_values", values)

    @property
    def pair(self) -> str:
        return f"{self.base_currency}{self.quote_currency}"


@dataclass(frozen=True, slots=True)
class CrossAssetLgmSpec:
    """Resolved ordered IR and FX components for one cross-asset process."""

    domestic_currency: str
    currencies: tuple[str, ...]
    rate_params: tuple[tuple[str, LGMParams], ...]
    rate_curves: tuple[tuple[str, _DiscountCurve], ...]
    fx_factors: tuple[FxLgmFactor, ...]
    correlation: tuple[tuple[float, ...], ...]
    measure: str
    process_clock: str

    def __post_init__(self) -> None:
        currencies = tuple(code.upper() for code in self.currencies)
        domestic = self.domestic_currency.upper()
        rate_codes = tuple(code.upper() for code, _ in self.rate_params)
        curve_codes = tuple(code.upper() for code, _ in self.rate_curves)
        factors = tuple(self.fx_factors)
        expected_fx = tuple((code, domestic) for code in currencies[1:])
        actual_fx = tuple((factor.base_currency, factor.quote_currency) for factor in factors)
        factor_order = len(currencies) + len(factors)
        corr = np.asarray(self.correlation, dtype=float)
        if (not currencies or any(len(code) != 3 or not code.isalpha() for code in currencies)
                or len(currencies) != len(set(currencies))
                or currencies[0] != domestic or rate_codes != currencies
                or curve_codes not in {(), currencies} or actual_fx != expected_fx
                or corr.shape != (factor_order, factor_order)
                or not np.isfinite(corr).all()
                or not np.allclose(corr, corr.T, atol=1e-13, rtol=0)
                or not np.allclose(np.diag(corr), 1.0, atol=1e-13, rtol=0)
                or np.linalg.eigvalsh(corr)[0] < -1e-12
                or self.measure != "LGM"
                or not isinstance(self.process_clock, str) or not self.process_clock.strip()):
            raise ValueError("invalid ordered LGM cross-asset model specification")
        params = dict(self.rate_params)
        for currency in currencies:
            model = params[currency]
            if model.model_reference_date is None or model.model_day_counter is None:
                raise ValueError(f"{currency} LGM reference date and clock must be resolved explicitly")
        if self.rate_curves:
            curves = dict(self.rate_curves)
            references = {curve.reference_date for curve in curves.values()}
            if len(references) != 1:
                raise ValueError("cross-asset curves must share an explicit reference date")
            for currency in currencies:
                model, curve = params[currency], curves[currency]
                if model.model_reference_date != curve.reference_date:
                    raise ValueError(f"{currency} LGM reference date differs from its curve")
                if model.model_day_counter != curve.day_counter:
                    raise ValueError(f"{currency} LGM clock differs from its curve clock")
        object.__setattr__(self, "domestic_currency", domestic)
        object.__setattr__(self, "currencies", currencies)
        object.__setattr__(self, "rate_params", tuple((code.upper(), value)
                                                       for code, value in self.rate_params))
        object.__setattr__(self, "rate_curves", tuple((code.upper(), value)
                                                       for code, value in self.rate_curves))
        object.__setattr__(self, "correlation", tuple(map(tuple, corr)))
        object.__setattr__(self, "process_clock", self.process_clock.strip())

    @property
    def factor_order(self) -> tuple[str, ...]:
        return tuple(f"IR:{code}" for code in self.currencies) + tuple(
            f"FX:{factor.pair}" for factor in self.fx_factors)


@dataclass(frozen=True, slots=True)
class CrossAssetTransitionMoments:
    start: float
    end: float
    factor_order: tuple[str, ...]
    mean: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...]


@dataclass(frozen=True, slots=True)
class FxVarianceCoefficients:
    """Fixed rate/correlation terms for the FX variance's exact sigma quadratic.

    ``constant + 2 * sum(linear[i] * sigma[i]) +
    sum(quadratic[i] * sigma[i]**2)`` preserves every rate/FX correlation
    term in the ordered cross-asset diffusion. Coefficients are local to one
    immutable model specification and expiry.
    """

    constant: float
    linear: tuple[float, ...]
    quadratic: tuple[float, ...]

    def __post_init__(self) -> None:
        linear = tuple(float(value) for value in self.linear)
        quadratic = tuple(float(value) for value in self.quadratic)
        if (not isfinite(self.constant) or self.constant < -1e-12
                or len(linear) != len(quadratic)
                or not linear or not all(isfinite(value) for value in (*linear, *quadratic))
                or any(value < 0 for value in quadratic)):
            raise ValueError("invalid cross-asset FX variance coefficients")
        object.__setattr__(self, "linear", linear)
        object.__setattr__(self, "quadratic", quadratic)

    def evaluate(self, sigma_values: tuple[float, ...]) -> float:
        sigmas = tuple(float(value) for value in sigma_values)
        if (len(sigmas) != len(self.linear)
                or not all(isfinite(value) and value >= 0 for value in sigmas)):
            raise ValueError("FX sigma values differ from the precomputed variance buckets")
        variance = self.constant + sum(
            2.0 * coefficient * sigma + quadratic * sigma * sigma
            for coefficient, quadratic, sigma in zip(
                self.linear, self.quadratic, sigmas, strict=True)
        )
        if not isfinite(variance) or variance < -1e-12:
            raise ArithmeticError("cross-asset FX variance is invalid")
        return max(variance, 0.0)


def _segments(spec: CrossAssetLgmSpec, start: float, end: float) -> tuple[float, ...]:
    edges = {start, end}
    for _, params in spec.rate_params:
        edges.update(t for t in (*params.alpha_times, *params.kappa_times) if start < t < end)
    for factor in spec.fx_factors:
        edges.update(t for t in factor.sigma_times if start < t < end)
    return tuple(sorted(edges))


def _transition_kernel(spec: CrossAssetLgmSpec, start: float, end: float,
                       *, require_fx_curves: bool) -> CrossAssetTransitionMoments:
    if not isfinite(start) or not isfinite(end) or start < 0 or start >= end:
        raise ValueError("cross-asset transition times must be finite and increasing")
    params = tuple(value for _, value in spec.rate_params)
    curves = tuple(value for _, value in spec.rate_curves)
    models = tuple(LGM1F(value) for value in params)
    n_rates, n_fx = len(params), len(spec.fx_factors)
    dim, corr = n_rates + n_fx, np.asarray(spec.correlation, dtype=float)
    if curves:
        for curve in curves:
            if end > curve.horizon:
                raise ValueError("cross-asset transition exceeds a configured curve horizon")
    elif spec.fx_factors and require_fx_curves:
        raise ValueError("FX transition means require explicit dated curves for every currency")

    covariance = np.zeros((dim, dim), dtype=float)
    alpha_products = np.zeros((n_rates, n_rates), dtype=float)
    int_h2 = np.zeros(n_rates, dtype=float)
    int_h_self = np.zeros(n_rates, dtype=float)
    int_h_pair = np.zeros((n_rates, n_rates), dtype=float)
    int_h_rate_pair = np.zeros((n_rates, n_rates), dtype=float)
    int_rate_sigma = np.zeros((n_rates, n_fx), dtype=float)
    int_h_rate_sigma = np.zeros((n_rates, n_fx), dtype=float)
    int_sigma2 = np.zeros(n_fx, dtype=float)

    nodes, weights = np.polynomial.legendre.leggauss(64)
    edges = _segments(spec, start, end)
    for left, right in zip(edges, edges[1:]):
        midpoint, half = 0.5 * (left + right), 0.5 * (right - left)
        points, ws = midpoint + half * nodes, half * weights
        alpha = np.asarray([effective_alpha(value, midpoint) for value in params])
        h = np.asarray([[model.H(float(t)) for t in points] for model in models])
        sigma = np.asarray([factor.sigma_values[
            int(np.searchsorted(factor.sigma_times, midpoint, side="right"))]
            for factor in spec.fx_factors])
        diffusion = np.zeros((len(points), dim, dim), dtype=float)
        for i in range(n_rates):
            diffusion[:, i, i] = alpha[i]
        for j, factor in enumerate(spec.fx_factors):
            foreign = spec.currencies.index(factor.base_currency)
            row = n_rates + j
            diffusion[:, row, 0] = (models[0].H(end) - h[0]) * alpha[0]
            diffusion[:, row, foreign] = -(models[foreign].H(end) - h[foreign]) * alpha[foreign]
            diffusion[:, row, n_rates + j] = sigma[j]
        q_rows = np.einsum("nij,jk,nlk->nil", diffusion, corr, diffusion)
        covariance += np.einsum("n,nij->ij", ws, q_rows)

        width = right - left
        alpha_products += np.outer(alpha, alpha) * width
        for i in range(n_rates):
            int_h2[i] += float(np.dot(ws, h[i] * h[i])) * alpha[i] ** 2
            int_h_self[i] += float(np.dot(ws, h[i])) * alpha[i] ** 2
            for k in range(n_rates):
                int_h_pair[i, k] += float(np.dot(ws, h[i] * h[k])) * alpha[i] * alpha[k]
                int_h_rate_pair[i, k] += float(np.dot(ws, h[i])) * alpha[i] * alpha[k]
            for j in range(n_fx):
                int_rate_sigma[i, j] += alpha[i] * sigma[j] * width
                int_h_rate_sigma[i, j] += float(np.dot(ws, h[i])) * alpha[i] * sigma[j]
        int_sigma2 += sigma * sigma * width

    # Match ORE's exact IR variance identities and preserve its factor prefix.
    for i, model in enumerate(models):
        covariance[i, i] = model.zeta(end) - model.zeta(start)
        for j in range(i):
            covariance[i, j] = covariance[j, i] = corr[i, j] * alpha_products[i, j]
    if (not np.isfinite(covariance).all()
            or not np.allclose(covariance, covariance.T, atol=1e-13, rtol=0)):
        raise ArithmeticError("cross-asset covariance is nonfinite or asymmetric")
    covariance = 0.5 * (covariance + covariance.T)
    psd_factor(covariance)

    means = np.zeros(dim, dtype=float)
    for i in range(1, n_rates):
        means[i] = -int_h_self[i] + corr[0, i] * int_h_rate_pair[0, i]
        # ORE CrossAssetStateProcess binds foreign IR i to its own FX i - 1.
        fx_index = i - 1
        if fx_index >= n_fx:
            raise ValueError("foreign interest-rate factors require their ordered domestic FX factor")
        means[i] -= corr[i, n_rates + fx_index] * int_rate_sigma[i, fx_index]
    for j, factor in enumerate(spec.fx_factors):
        foreign = spec.currencies.index(factor.base_currency)
        domestic_end, foreign_end = models[0].H(end), models[foreign].H(end)
        domestic_start, foreign_start = models[0].H(start), models[foreign].H(start)
        rho_df = corr[0, foreign]
        rho_dx = corr[0, n_rates + j]
        rho_fx = corr[foreign, n_rates + j]
        if not curves:
            continue
        curve_dom, curve_for = curves[0], curves[foreign]
        discounts = (float(curve_dom.discount(start)), float(curve_dom.discount(end)),
                     float(curve_for.discount(start)), float(curve_for.discount(end)))
        if not all(isfinite(value) and value > 0 for value in discounts):
            raise ValueError("cross-asset dated curve discounts must be positive and finite")
        carry = log(discounts[3] / discounts[2] * discounts[0] / discounts[1])
        mean = carry - 0.5 * int_sigma2[j]
        mean += 0.5 * (domestic_end**2 * models[0].zeta(end)
                       - domestic_start**2 * models[0].zeta(start) - int_h2[0])
        mean -= 0.5 * (foreign_end**2 * models[foreign].zeta(end)
                       - foreign_start**2 * models[foreign].zeta(start) - int_h2[foreign])
        mean -= foreign_end * (-int_h_self[foreign]
            + rho_df * int_h_rate_pair[0, foreign]
            - rho_fx * int_rate_sigma[foreign, j])
        mean += -int_h2[foreign] + rho_df * int_h_pair[0, foreign]
        mean -= rho_fx * int_h_rate_sigma[foreign, j]
        # ORE fx_expectation_1 weights the domestic IR/FX correlation by H_0.
        mean += rho_dx * int_h_rate_sigma[0, j]
        means[n_rates + j] = mean
    if not np.isfinite(means).all():
        raise ArithmeticError("cross-asset conditional mean is nonfinite")
    return CrossAssetTransitionMoments(start, end, spec.factor_order,
        tuple(map(float, means)), tuple(map(tuple, covariance)))


def cross_asset_transition(spec: CrossAssetLgmSpec, start: float,
                           end: float) -> CrossAssetTransitionMoments:
    """Return conditional LGM states and oriented FX log-spot increments."""
    return _transition_kernel(spec, start, end, require_fx_curves=True)


def cross_asset_fx_variance(spec: CrossAssetLgmSpec, expiry: float,
                            fx_index: int = 0) -> float:
    """Return the ORE effective FX variance from the same transition kernel."""
    if isinstance(fx_index, bool) or not isinstance(fx_index, int):
        raise ValueError("FX factor index must be an integer in configured FX order")
    if fx_index < 0 or fx_index >= len(spec.fx_factors):
        raise ValueError("FX factor index is outside configured FX order")
    moments = _transition_kernel(spec, 0.0, expiry, require_fx_curves=False)
    value = moments.covariance[len(spec.currencies) + fx_index][len(spec.currencies) + fx_index]
    if not isfinite(value) or value < -1e-12:
        raise ArithmeticError("cross-asset FX variance is invalid")
    return max(value, 0.0)


def cross_asset_fx_variance_coefficients(
    spec: CrossAssetLgmSpec,
    expiry: float,
    fx_index: int = 0,
) -> FxVarianceCoefficients:
    """Precompute the quadrature terms that do not depend on FX sigma values.

    On each interval split by rate alpha/kappa knots and FX sigma knots, the
    ordered FX diffusion is ``(alpha_d*(H_d(T)-H_d(t)),
    -alpha_f*(H_f(T)-H_f(t)), sigma_j)``. Applying the configured correlation
    matrix gives one fixed rate-rate integral, one linear coefficient for
    each sigma bucket (including both IR/FX cross-correlations), and the
    bucket's sigma-squared interval width. This is the same 64-point
    Gauss-Legendre integration used by ``cross_asset_fx_variance``; only the
    sigma-independent integrals are computed once.
    """
    if not isfinite(expiry) or expiry <= 0:
        raise ValueError("FX variance expiry must be positive and finite")
    if isinstance(fx_index, bool) or not isinstance(fx_index, int):
        raise ValueError("FX factor index must be an integer in configured FX order")
    if fx_index < 0 or fx_index >= len(spec.fx_factors):
        raise ValueError("FX factor index is outside configured FX order")

    params = tuple(value for _, value in spec.rate_params)
    models = tuple(LGM1F(value) for value in params)
    n_rates = len(params)
    factor = spec.fx_factors[fx_index]
    foreign = spec.currencies.index(factor.base_currency)
    correlation = np.asarray(spec.correlation, dtype=float)
    nodes, weights = np.polynomial.legendre.leggauss(64)
    edges = _segments(spec, 0.0, expiry)
    constant = 0.0
    linear = np.zeros(len(factor.sigma_values), dtype=float)
    quadratic = np.zeros(len(factor.sigma_values), dtype=float)
    domestic_end = models[0].H(expiry)
    foreign_end = models[foreign].H(expiry)
    rho_df = correlation[0, foreign]
    rho_dx = correlation[0, n_rates + fx_index]
    rho_fx = correlation[foreign, n_rates + fx_index]

    for left, right in zip(edges, edges[1:]):
        midpoint, half = 0.5 * (left + right), 0.5 * (right - left)
        points = midpoint + half * nodes
        quadrature_weights = half * weights
        alpha_dom = effective_alpha(params[0], midpoint)
        alpha_for = effective_alpha(params[foreign], midpoint)
        domestic_loading = alpha_dom * np.asarray(
            [domestic_end - models[0].H(float(point)) for point in points])
        foreign_loading = -alpha_for * np.asarray(
            [foreign_end - models[foreign].H(float(point)) for point in points])
        rate_variance = (
            domestic_loading * domestic_loading
            + foreign_loading * foreign_loading
            + 2.0 * rho_df * domestic_loading * foreign_loading
        )
        bucket = int(np.searchsorted(factor.sigma_times, midpoint, side="right"))
        constant += float(np.dot(quadrature_weights, rate_variance))
        linear[bucket] += float(np.dot(
            quadrature_weights,
            rho_dx * domestic_loading + rho_fx * foreign_loading,
        ))
        quadratic[bucket] += float(np.sum(quadrature_weights))

    return FxVarianceCoefficients(
        constant, tuple(map(float, linear)), tuple(map(float, quadratic)))


__all__ = [
    "CrossAssetLgmSpec", "CrossAssetTransitionMoments", "FxLgmFactor",
    "FxVarianceCoefficients", "cross_asset_fx_variance",
    "cross_asset_fx_variance_coefficients", "cross_asset_transition",
]
