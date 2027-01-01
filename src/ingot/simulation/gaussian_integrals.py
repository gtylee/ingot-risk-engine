"""Quadrature and stable analytic integrals of exponential LGM loading functions."""
from __future__ import annotations

from functools import lru_cache
from math import exp, expm1, factorial, isfinite, sqrt

import numpy as np


@lru_cache(maxsize=8)
def gauss_legendre_rule(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Cache only immutable, model-independent integration coordinates."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    nodes.setflags(write=False)
    weights.setflags(write=False)
    return nodes, weights


def exponential_moment(kappa: float, width: float, degree: int = 0) -> float:
    """Return integral_0^width s**degree exp(-kappa*s) ds."""
    if not isfinite(kappa) or not isfinite(width) or width < 0 or degree < 0 or not isinstance(degree, int):
        raise ValueError("invalid exponential moment arguments")
    if width == 0:
        return 0.0
    x = kappa * width
    if abs(x) < 4.0:
        term = 1.0
        total = 1.0 / (degree + 1)
        for n in range(1, 80):
            term *= -x / n
            add = term / (degree + n + 1)
            total += add
            if abs(add) <= 1e-17 * abs(total):
                break
        return width ** (degree + 1) * total
    value = -expm1(-x) / kappa
    for n in range(1, degree + 1):
        value = (n * value - width ** n * exp(-x)) / kappa
    return value


def integrated_decay(kappa: float, width: float) -> float:
    """Integral of exp(-kappa*s), with the exact zero-kappa limit."""
    return exponential_moment(kappa, width)


def primitive_integral(kappa: float, width: float) -> float:
    """Integral of F_k(s), where F_k(s)=integral_0^s exp(-k*t) dt."""
    if not isfinite(kappa) or not isfinite(width) or width < 0:
        raise ValueError("invalid primitive integral arguments")
    if width == 0:
        return 0.0
    x = kappa * width
    if abs(x) < 0.5:
        total = 0.0
        term = 1.0
        for n in range(50):
            add = term / (n + 2)
            total += add
            term *= -x / (n + 2)
            if abs(add) <= 1e-17 * abs(total):
                break
        return width * width * total
    return (width - integrated_decay(kappa, width)) / kappa


def primitive_product_integral(kappa_a: float, kappa_b: float, width: float) -> float:
    """Integral of F_a(s) F_b(s), analytic also at zero/canceling kappas."""
    if not all(isfinite(x) for x in (kappa_a, kappa_b, width)) or width < 0:
        raise ValueError("invalid primitive product arguments")
    if width == 0:
        return 0.0
    xa, xb = kappa_a * width, kappa_b * width
    if abs(xa) + abs(xb) < 1.5:
        total = 0.0
        for m in range(24):
            for n in range(24):
                total += ((-xa) ** m * (-xb) ** n
                          / (factorial(m + 1) * factorial(n + 1) * (m + n + 3)))
        return width ** 3 * total
    if min(abs(xa), abs(xb)) < 0.15:
        small, large = (kappa_a, kappa_b) if abs(xa) < abs(xb) else (kappa_b, kappa_a)
        total = 0.0
        for m in range(18):
            power = m + 1
            moment = (width ** (power + 1) / (power + 1)
                      - exponential_moment(large, width, power)) / large
            total += (-small) ** m / factorial(m + 1) * moment
        return total
    return (width - integrated_decay(kappa_a, width) - integrated_decay(kappa_b, width)
            + integrated_decay(kappa_a + kappa_b, width)) / (kappa_a * kappa_b)


def psd_factor(covariance: np.ndarray) -> np.ndarray:
    """Rank-aware factor L with L L.T = covariance, without diagonal jitter."""
    matrix = np.asarray(covariance, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not np.isfinite(matrix).all():
        raise ValueError("covariance must be a finite square matrix")
    if not np.allclose(matrix, matrix.T, atol=1e-13, rtol=1e-13):
        raise ValueError("covariance must be symmetric")
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
    scale = max(float(np.max(np.abs(values))), 1e-300)
    if float(values[0]) < -1e-12 * scale:
        raise ValueError("covariance must be positive semidefinite")
    active = values > 1e-13 * scale
    factor = vectors[:, active] * np.sqrt(values[active])
    factor.setflags(write=False)
    return factor
