"""Conditional Gaussian endpoint moments for domestic-measure path pricing."""
from __future__ import annotations

from typing import Mapping

import numpy as np

from .domestic_paths import DomesticGaussianPaths
from .domestic_transition import (DomesticGaussianSpec, domestic_transition,
                                  innovation_cross_covariance)
from .lgm import LGM1F

_FX_WEIGHT = np.array((0.0, 0.0, 1.0, -1.0, 1.0))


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


class DomesticGaussianMomentCache:
    """Cache exact conditional means and cross-time covariances for one path set."""

    def __init__(self, spec: DomesticGaussianSpec, paths: DomesticGaussianPaths,
                 reset_adjustments: Mapping) -> None:
        self.spec = spec
        self.paths = paths
        date_index = {day: i for i, day in enumerate(paths.grid.calendar_dates)}
        self.reset_adjustments_by_time = {
            paths.grid.model_times[date_index[day]]: value
            for day, value in reset_adjustments.items() if day in date_index
        }
        self.transitions = {}
        self.cross_covariances = {}
        self.domestic_model = LGM1F(spec.domestic)
        self.foreign_model = LGM1F(spec.foreign)

    def _transition(self, start: float, end: float):
        key = (start, end)
        if key not in self.transitions:
            self.transitions[key] = domestic_transition(self.spec, start, end, 0.0, 0.0)
        return self.transitions[key]

    def _cross_covariance(self, start: float, end_a: float, weight_a: np.ndarray,
                          end_b: float, weight_b: np.ndarray) -> float:
        key = (start, end_a, end_b)
        if key not in self.cross_covariances:
            self.cross_covariances[key] = np.asarray(innovation_cross_covariance(
                self.spec, start, end_a, start, end_b))
        return float(weight_a @ self.cross_covariances[key] @ weight_b)

    def expectation(self, row: int,
                    terms: Mapping[tuple[str, float], float]) -> np.ndarray:
        """Return pathwise E[exp(sum(coeff * endpoint)) | state at grid row]."""
        t = self.paths.grid.model_times[row]
        domestic_state = self.paths.rate_domestic[row]
        foreign_state = self.paths.rate_foreign[row]
        log_fx = self.paths.log_fx_spot[row]
        variables = []
        for (kind, end), coefficient in terms.items():
            if abs(coefficient) < 1e-16:
                continue
            if end <= t:
                raise ValueError("known Gaussian fixing must be factored from the expectation")
            moment = self._transition(t, end)
            covariance = np.asarray(moment.covariance)
            if kind == "DOMESTIC_RATE":
                weight = np.array((1., 0., 0., 0., 0.))
                mean = domestic_state + moment.mean[0]
            elif kind == "FOREIGN_RATE":
                weight = np.array((0., 1., 0., 0., 0.))
                mean = foreign_state + moment.mean[1]
            elif kind in {"FX", "FX_RESET"}:
                weight = _FX_WEIGHT
                mean = (log_fx + moment.mean[2] - moment.mean[3] + moment.mean[4]
                        - 0.5 * covariance[4, 4]
                        + (self.domestic_model.H(end) - self.domestic_model.H(t))
                        * domestic_state
                        - (self.foreign_model.H(end) - self.foreign_model.H(t))
                        * foreign_state)
                if kind == "FX_RESET":
                    mean += np.log(self.reset_adjustments_by_time[end])
            elif kind == "DOMESTIC_ACCOUNT":
                weight = np.array((0., 0., 1., 0., 0.))
                mean = (moment.mean[2]
                        + (self.domestic_model.H(end) - self.domestic_model.H(t))
                        * domestic_state)
            else:
                raise ValueError(f"unsupported Gaussian moment variable {kind}")
            variables.append((kind, end, weight, coefficient, mean, covariance))
        if not variables:
            return np.ones(len(self.paths.identity.path_ids))
        means = np.stack([np.asarray(variable[4], dtype=float)
                          for variable in variables], axis=-1)
        coefficients = np.asarray([variable[3] for variable in variables], dtype=float)
        covariance = np.zeros((len(variables), len(variables)))
        for i, (_, end_a, weight_a, _, _, cov_a) in enumerate(variables):
            for j, (_, end_b, weight_b, _, _, _) in enumerate(variables):
                covariance[i, j] = (float(weight_a @ cov_a @ weight_b)
                                    if end_a == end_b else self._cross_covariance(
                                        t, end_a, weight_a, end_b, weight_b))
        return gaussian_exponential_moment(means, covariance, coefficients)
