"""Exact conditional Gaussian moments under the domestic bank-account measure.

The five coordinates are (x_d(b), x_f(b), J_d, J_f, Z_X), with
J_i = integral_a^b r_i dt and Z_X = integral_a^b v dW_X. FX is domestic
currency per unit foreign currency. This module does not generate paths.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import isfinite, log

import numpy as np

from .gaussian_integrals import primitive_integral, primitive_product_integral, psd_factor
from .lgm import DiscountCurve, LGM1F, LGMParams
from .lgm_coordinates import effective_alpha, loading_derivative, piecewise_value


@dataclass(frozen=True, slots=True)
class DomesticGaussianSpec:
    domestic: LGMParams
    foreign: LGMParams
    domestic_curve: DiscountCurve
    foreign_curve: DiscountCurve
    fx_times: tuple[float, ...]
    fx_values: tuple[float, ...]
    correlation: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        knots = tuple(float(t) for t in self.fx_times)
        vols = tuple(float(v) for v in self.fx_values)
        if (len(vols) != len(knots) + 1 or not all(isfinite(x) for x in (*knots, *vols))
                or any(t <= 0 for t in knots) or any(b <= a for a, b in zip(knots, knots[1:]))
                or any(v < 0 for v in vols)):
            raise ValueError("FX volatility requires ordered positive knots and non-negative values")
        matrix = np.asarray(self.correlation, dtype=float)
        if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                or not np.allclose(matrix, matrix.T, atol=1e-13, rtol=0)
                or not np.allclose(np.diag(matrix), 1.0, atol=1e-13, rtol=0)):
            raise ValueError("correlation must be a symmetric three-driver matrix with unit diagonal")
        if np.linalg.eigvalsh(matrix)[0] < -1e-12:
            raise ValueError("correlation must be positive semidefinite")
        if (self.domestic.model_reference_date is not None
                and self.domestic.model_reference_date != self.domestic_curve.reference_date):
            raise ValueError("domestic model reference date differs from curve")
        if (self.foreign.model_reference_date is not None
                and self.foreign.model_reference_date != self.foreign_curve.reference_date):
            raise ValueError("foreign model reference date differs from curve")
        if (self.domestic.model_day_counter is not None
                and self.domestic.model_day_counter != self.domestic_curve.day_counter):
            raise ValueError("domestic model clock differs from curve")
        if (self.foreign.model_day_counter is not None
                and self.foreign.model_day_counter != self.foreign_curve.day_counter):
            raise ValueError("foreign model clock differs from curve")
        if (self.domestic_curve.reference_date != self.foreign_curve.reference_date
                or self.domestic_curve.day_counter != self.foreign_curve.day_counter):
            raise ValueError("domestic and foreign curves require a common model clock")
        object.__setattr__(self, "fx_times", knots)
        object.__setattr__(self, "fx_values", vols)
        object.__setattr__(self, "correlation", tuple(map(tuple, matrix)))


@dataclass(frozen=True, slots=True)
class TransitionMoments:
    """Immutable mean and covariance of (xd, xf, Jd, Jf, ZX)."""
    start: float
    end: float
    mean: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...]

    @property
    def log_fx_mean(self) -> float:
        return self.mean[2] - self.mean[3] - 0.5 * self.covariance[4][4]

    @property
    def log_fx_variance(self) -> float:
        weights = np.array((0., 0., 1., -1., 1.))
        return float(weights @ np.asarray(self.covariance) @ weights)

    def rank_factor(self) -> np.ndarray:
        return psd_factor(np.asarray(self.covariance))


def _segments(spec: DomesticGaussianSpec, left: float, right: float) -> tuple[float, ...]:
    return tuple(sorted({left, right, *(t for p in (spec.domestic, spec.foreign)
                                         for t in (*p.alpha_times, *p.kappa_times) if left < t < right),
                         *(t for t in spec.fx_times if left < t < right)}))


def _check_interval(start: float, end: float) -> None:
    if not all(isfinite(t) for t in (start, end)) or start < 0 or end < start:
        raise ValueError("transition interval must be finite, ordered and non-negative")


def _d_integral(params: LGMParams, end: float, left: float, width: float) -> float:
    model = LGM1F(params)
    kappa = piecewise_value(params.kappa_times, params.kappa_values, left)
    initial = model.H(end) - model.H(left)
    return initial * width - loading_derivative(params, left) * primitive_integral(kappa, width)


def _dd_integral(first: LGMParams, first_end: float, second: LGMParams,
                 second_end: float, left: float, width: float) -> float:
    first_model, second_model = LGM1F(first), LGM1F(second)
    ka = piecewise_value(first.kappa_times, first.kappa_values, left)
    kb = piecewise_value(second.kappa_times, second.kappa_values, left)
    ga = loading_derivative(first, left)
    gb = loading_derivative(second, left)
    da = first_model.H(first_end) - first_model.H(left)
    db = second_model.H(second_end) - second_model.H(left)
    return (da * db * width - da * gb * primitive_integral(kb, width)
            - db * ga * primitive_integral(ka, width)
            + ga * gb * primitive_product_integral(ka, kb, width))


def _rate_drift(params: LGMParams, left: float, width: float) -> float:
    kappa = piecewise_value(params.kappa_times, params.kappa_values, left)
    h = LGM1F(params).H(left) * width + loading_derivative(params, left) * primitive_integral(kappa, width)
    alpha = effective_alpha(params, left)
    return alpha * alpha * h


class GaussianRateIntegralMemo:
    """Bounded, explicitly owned reuse of pure LGM loading integrals.

    Cache only scalar analytic integrals keyed by complete immutable LGM
    parameters and exact segment/expiry coordinates. Neither FX sigmas,
    mutable market curves, transition moments nor prices enter the cache.
    A calibration bootstrap owns one memo for that fit; this class has no
    process-global or cross-market state.
    """

    __slots__ = ("d", "dd", "drift")

    def __init__(self) -> None:
        self.d = lru_cache(maxsize=16_384)(_d_integral)
        self.dd = lru_cache(maxsize=16_384)(_dd_integral)
        self.drift = lru_cache(maxsize=16_384)(_rate_drift)


def innovation_cross_covariance(spec: DomesticGaussianSpec, first_start: float, first_end: float,
                                second_start: float, second_end: float, *,
                                integral_memo: GaussianRateIntegralMemo | None = None
                                ) -> tuple[tuple[float, ...], ...]:
    """Covariance of two interval innovations, integrated on support overlap."""
    _check_interval(first_start, first_end)
    _check_interval(second_start, second_end)
    left, right = max(first_start, second_start), min(first_end, second_end)
    total = np.zeros((5, 5), dtype=float)
    if right <= left:
        return tuple(map(tuple, total))
    domestic, foreign = spec.domestic, spec.foreign
    d = _d_integral if integral_memo is None else integral_memo.d
    dd = _dd_integral if integral_memo is None else integral_memo.dd
    drivers = [0, 1, 0, 1, 2]
    correlations = np.asarray(spec.correlation)[np.ix_(drivers, drivers)]
    edges = _segments(spec, left, right)
    for l, r in zip(edges, edges[1:]):
        width = r - l
        ad, af = effective_alpha(domestic, l), effective_alpha(foreign, l)
        v = piecewise_value(spec.fx_times, spec.fx_values, l)
        volatility = np.array((ad, af, ad, af, v))
        # Coordinates x_d, x_f, J_d, J_f, Z_X. The two integrated
        # coordinates have different row and column expiry clocks.
        xd, xf = d(domestic, first_end, l, width), d(foreign, first_end, l, width)
        yd, yf = d(domestic, second_end, l, width), d(foreign, second_end, l, width)
        plain = (width, width, yd, yf, width)
        integrals = np.array((
            plain, plain,
            (xd, xd, dd(domestic, first_end, domestic, second_end, l, width),
             dd(domestic, first_end, foreign, second_end, l, width), xd),
            (xf, xf, dd(foreign, first_end, domestic, second_end, l, width),
             dd(foreign, first_end, foreign, second_end, l, width), xf),
            plain,
        ))
        # Elementwise only. Keep scalar product order and accumulate
        # segments sequentially, including unequal interval endpoints.
        total += correlations * volatility[:, None] * volatility * integrals
    return tuple(map(tuple, total))


def domestic_transition(spec: DomesticGaussianSpec, start: float, end: float,
                        domestic_state: float, foreign_state: float, *,
                        integral_memo: GaussianRateIntegralMemo | None = None) -> TransitionMoments:
    """Exact conditional means and covariance under the domestic account."""
    _check_interval(start, end)
    if not isfinite(domestic_state) or not isfinite(foreign_state):
        raise ValueError("initial LGM states must be finite")
    if end > min(spec.domestic_curve.horizon, spec.foreign_curve.horizon):
        raise ValueError("transition exceeds a source curve horizon")
    models = (LGM1F(spec.domestic), LGM1F(spec.foreign))
    covariance = np.asarray(innovation_cross_covariance(
        spec, start, end, start, end, integral_memo=integral_memo))
    covariance = (covariance + covariance.T) / 2
    psd_factor(covariance)
    drift_d = drift_f = 0.0
    edges = _segments(spec, start, end)
    drift = _rate_drift if integral_memo is None else integral_memo.drift
    for left, right in zip(edges, edges[1:]):
        width = right - left
        af = effective_alpha(spec.foreign, left)
        v = piecewise_value(spec.fx_times, spec.fx_values, left)
        drift_d += drift(spec.domestic, left, width)
        drift_f += drift(spec.foreign, left, width) + spec.correlation[1][2] * af * v * width
    def forward_log_ratio(curve: DiscountCurve) -> float:
        first, last = float(curve.discount(start)), float(curve.discount(end))
        if not all(isfinite(x) and x > 0 for x in (first, last)):
            raise ValueError("source curve discounts must be finite and positive")
        return log(first / last)
    states = (domestic_state, foreign_state)
    integrated = []
    for i, curve in enumerate((spec.domestic_curve, spec.foreign_curve)):
        h = models[i].H
        integrated.append(forward_log_ratio(curve) + (h(end) - h(start)) * states[i]
                          + 0.5 * (h(end) ** 2 - h(start) ** 2) * models[i].zeta(start)
                          + 0.5 * covariance[i + 2, i + 2]
                          - (covariance[3, 4] if i == 1 else 0.0))
    mean = (domestic_state - drift_d, foreign_state - drift_f,
            integrated[0], integrated[1], 0.0)
    if not all(isfinite(x) for x in mean) or not np.isfinite(covariance).all():
        raise ArithmeticError("non-finite domestic transition moments")
    return TransitionMoments(start, end, mean, tuple(map(tuple, covariance)))
