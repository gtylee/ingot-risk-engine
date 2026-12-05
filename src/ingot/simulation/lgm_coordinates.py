"""Deterministic LGM loading and centered Hull–White coordinate identities."""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite

import numpy as np

from .gaussian_integrals import exponential_moment
from .lgm import LGM1F, LGMParams


def piecewise_value(knots: tuple[float, ...], values: tuple[float, ...], time: float) -> float:
    if not isfinite(time) or time < 0:
        raise ValueError("model time must be finite and non-negative")
    return values[int(np.searchsorted(knots, time, side="right"))]


def effective_alpha(params: LGMParams, time: float) -> float:
    """Square root of the instantaneous LGM variance rate, alpha/scaling."""
    return piecewise_value(params.alpha_times, params.alpha_values, time) / params.scaling


def loading_derivative(params: LGMParams, time: float) -> float:
    """H'(time) = scaling * exp(-integral_0^time kappa)."""
    if not isfinite(time) or time < 0:
        raise ValueError("model time must be finite and non-negative")
    edges = (0.0, *(k for k in params.kappa_times if k < time), time)
    accumulated = sum((right - left) * piecewise_value(params.kappa_times, params.kappa_values, left)
                      for left, right in zip(edges, edges[1:]))
    return params.scaling * exp(-accumulated)


def centered_mean(params: LGMParams, time: float) -> float:
    """Mean m of y=H'(x+H*zeta) under the currency bank-account measure."""
    if not isfinite(time) or time < 0:
        raise ValueError("model time must be finite and non-negative")
    model = LGM1F(params)
    edges = sorted({0.0, time, *(k for k in (*params.alpha_times, *params.kappa_times) if 0 < k < time)})
    integral = 0.0
    for left, right in zip(edges, edges[1:]):
        width = right - left
        kappa = piecewise_value(params.kappa_times, params.kappa_values, left)
        alpha = effective_alpha(params, left)
        g = loading_derivative(params, left)
        zeta = model.zeta(left)
        integral += g * (zeta * exponential_moment(kappa, width)
                         + alpha * alpha * exponential_moment(kappa, width, 1))
    return loading_derivative(params, time) * integral


@dataclass(frozen=True, slots=True)
class HullWhiteCoordinates:
    loading: float
    variance: float
    mean: float
    state: float
    centered_state: float
    short_rate_variance: float
    sigma: float
    kappa: float


def to_hull_white(params: LGMParams, time: float, lgm_state: float) -> HullWhiteCoordinates:
    """Return y, z=y-m and sigma without equating LGM alpha to HW sigma."""
    if not isfinite(lgm_state):
        raise ValueError("LGM state must be finite")
    model = LGM1F(params)
    h = model.H(time)
    zeta = model.zeta(time)
    g = loading_derivative(params, time)
    y = g * (lgm_state + h * zeta)
    mean = centered_mean(params, time)
    return HullWhiteCoordinates(g, zeta, mean, y, y - mean, g * g * zeta,
                                g * effective_alpha(params, time),
                                piecewise_value(params.kappa_times, params.kappa_values, time))


def from_hull_white(params: LGMParams, time: float, state: float) -> float:
    """Invert y=H'(x+H*zeta) for the original LGM state."""
    g = loading_derivative(params, time)
    if g <= 0 or not isfinite(state):
        raise ValueError("Hull–White state or loading is invalid")
    model = LGM1F(params)
    return state / g - model.H(time) * model.zeta(time)
