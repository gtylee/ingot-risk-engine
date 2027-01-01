"""Exact FX variance-coefficient preprocessing for a fixed LGM model."""
from __future__ import annotations

from .cross_asset_time_segments import cross_asset_time_segments

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np

from .gaussian_integrals import gauss_legendre_rule
from .lgm import LGM1F
from .lgm_coordinates import effective_alpha

if TYPE_CHECKING:
    from .cross_asset_lgm import CrossAssetLgmSpec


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
    nodes, weights = gauss_legendre_rule(64)
    edges = cross_asset_time_segments(spec, 0.0, expiry)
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
