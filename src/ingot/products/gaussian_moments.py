"""Small exact kernels for conditional Gaussian exponential moments."""
from __future__ import annotations

import numpy as np


def gaussian_exponential_moment(means: np.ndarray, covariance: np.ndarray,
                               coefficients: np.ndarray) -> np.ndarray:
    """Evaluate E[exp(c·X)] for Gaussian means in the final array dimension."""
    means = np.asarray(means, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    coefficients = np.asarray(coefficients, dtype=float)
    size = coefficients.size
    if (means.ndim < 1 or means.shape[-1] != size or size == 0
            or covariance.shape != (size, size)
            or not np.isfinite(means).all() or not np.isfinite(covariance).all()
            or not np.isfinite(coefficients).all()):
        raise ValueError("Gaussian mean, covariance and coefficient dimensions must agree and be finite")
    if not np.allclose(covariance, covariance.T, rtol=0.0, atol=1e-12):
        raise ValueError("Gaussian covariance must be symmetric")
    if float(np.linalg.eigvalsh(covariance).min()) < -1e-12:
        raise ValueError("Gaussian covariance must be positive semidefinite")
    variance = float(coefficients @ covariance @ coefficients)
    if variance < -1e-12:
        raise ValueError("Gaussian projected variance must be nonnegative")
    result = np.exp(np.einsum("...i,i->...", means, coefficients) + .5 * max(variance, 0.0))
    if not np.isfinite(result).all():
        raise ValueError("Gaussian exponential moment is nonfinite")
    return result
