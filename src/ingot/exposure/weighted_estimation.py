"""IID weighted exposure estimators. No scenario or pricing dependencies."""
from dataclasses import dataclass
from math import exp, pi, sqrt
from statistics import NormalDist

import numpy as np

from ingot.domain.exposure_request import DigitalCV, EmpiricalCDF


def normal_ramp_mean(strike, half_width):
    """Exact E_Q[clip((N(0,1)-lo)/(hi-lo),0,1)] under the nominal law."""
    def call(k):
        return exp(-k*k/2)/sqrt(2*pi) - k * NormalDist().cdf(-k)
    return (call(strike-half_width) - call(strike+half_width))/(2*half_width)


def fit_direction(normals, signed_marks, weights):
    """Ridge linear control score trained on a disjoint sample.

    Its normalized coefficient vector has standard-normal law under nominal
    independent Gaussian innovations regardless of the quality of the fit.
    """
    total = weights.sum()
    if total <= 0:
        return None
    w = weights/total
    x = normals - w@normals
    y = signed_marks - w@signed_marks
    if np.max(np.abs(y)) <= max(1., np.max(np.abs(signed_marks)))*1e-13:
        return None
    root = np.sqrt(w)
    a = x*root[:,None]
    b = y*root
    # Fixed ridge on standardized-coordinate regression, with dual solution
    # for fewer pilot observations than Brownian coordinates.
    ridge = 1e-3
    if len(b) < a.shape[1]:
        beta = a.T @ np.linalg.solve(a@a.T + ridge*np.eye(len(b)), b)
    else:
        beta = np.linalg.solve(a.T@a + ridge*np.eye(a.shape[1]), a.T@b)
    norm = np.linalg.norm(beta)
    return beta/norm if np.isfinite(norm) and norm > 1e-12 else None


def defensive_draws(rng, count, shift, nominal_weight):
    """Independent defensive mixture and exact Radon–Nikodym derivative Q/G."""
    shifted = rng.random(count) >= nominal_weight
    normals = rng.standard_normal((count, len(shift))) + shifted[:,None]*shift
    log_ratio = normals@shift - .5*(shift@shift)
    weights = np.exp(-np.logaddexp(np.log(nominal_weight),
                                   np.log1p(-nominal_weight)+log_ratio))
    if (not np.isfinite(weights).all() or (weights <= 0).any()
            or (weights > 1/nominal_weight + 1e-12).any()):
        raise ArithmeticError("defensive likelihood ratio invalid")
    return normals, weights


def tail_sums(exposure, values, grid):
    order = np.argsort(exposure, kind="stable")
    x = exposure[order]
    sums = np.r_[np.cumsum(values[order][::-1])[::-1], 0.]
    return sums[np.searchsorted(x, grid, side="right")]


def isotonic_decreasing(values):
    """Equal-grid-weight pool-adjacent-violators, bounded survival curve."""
    levels, counts = [], []
    for value in np.clip(values, 0., 1.):
        levels.append(value)
        counts.append(1)
        while len(levels)>1 and levels[-2]<levels[-1]:
            left, right = counts[-2:]
            levels[-2:] = [(left*levels[-2]+right*levels[-1])/(left+right)]
            counts[-2:] = [left+right]
    return np.repeat(levels, counts)


@dataclass(frozen=True, slots=True)
class PFEDiagnostic:
    status: str
    folds_used: int
    max_abs_beta: float
    max_monotonic_adjustment: float
    tail_probability: float


def estimate_pfe(signed_marks, normals, weights, quantile, method):
    """Pointwise raw-LR tail estimate, optional held-out digital correction.

    Production likelihood weights are not self-normalized: for fixed x,
    E_G[L*1(X>x)] = Q(X>x). CV control mean is exactly known under Q.
    Isotonic inversion is a nonlinear estimate, not an unbiased quantile.
    """
    exposure = np.maximum(signed_marks, 0.)
    if np.max(exposure) - np.min(exposure) <= max(np.max(exposure),1.)*1e-13:
        return float(exposure[0]), PFEDiagnostic("constant_sample",0,0.,0.,1-quantile)
    grid = np.unique(np.r_[0., exposure])
    tail = tail_sums(exposure, weights, grid)/len(weights)
    if isinstance(method, EmpiricalCDF):
        repaired = np.clip(tail, 0., 1.)
        index = np.searchsorted(-repaired, -(1-quantile))
        return float(grid[index]), PFEDiagnostic("weighted_empirical",0,0.,0.,1-quantile)
    if not isinstance(method, DigitalCV):
        raise TypeError("unsupported PFE method")
    strike = NormalDist().inv_cdf(quantile)
    mean = normal_ramp_mean(strike, method.half_width)
    corrected = np.zeros_like(grid)
    active, max_beta = 0, 0.
    for holdout in np.array_split(np.arange(len(weights)), method.folds):
        train = np.ones(len(weights),dtype=bool)
        train[holdout]=False
        direction = fit_direction(normals[train], signed_marks[train], weights[train])
        held_tail = tail_sums(exposure[holdout], weights[holdout], grid)/len(holdout)
        if direction is not None:
            scores = normals@direction
            h = np.clip((scores-strike+method.half_width)/(2*method.half_width),0.,1.)
            control = weights*h - mean
            train_control = control[train] - control[train].mean()
            variance = np.mean(train_control**2)
            if variance > 1e-14:
                beta = tail_sums(exposure[train], weights[train]*train_control, grid)/train.sum()/variance
                beta = np.clip(beta,-method.beta_limit,method.beta_limit)
                held_tail -= beta*control[holdout].mean()
                active += 1
                max_beta = max(max_beta, float(np.max(np.abs(beta))))
        corrected += len(holdout)/len(weights)*held_tail
    repaired = isotonic_decreasing(corrected)
    index = np.searchsorted(-repaired,-(1-quantile))
    if index >= len(grid):
        raise ArithmeticError("digital control CDF did not bracket PFE; no extra valuation performed")
    # Invert within the monotone grid, but retain the exact atom at zero.
    if index == 0:
        value = 0.
    else:
        width = repaired[index-1]-repaired[index]
        fraction = (repaired[index-1]-(1-quantile))/width if width>0 else 1.
        value = grid[index-1]+fraction*(grid[index]-grid[index-1])
    status = ("digital_crossfit" if active==method.folds else
              "partial_control" if active else "weighted_empirical_no_usable_control")
    # When no controls are usable, return the *same* empirical CDF estimator.
    if not active:
        value = grid[np.searchsorted(-np.clip(tail,0.,1.),-(1-quantile))]
    return float(value), PFEDiagnostic(status, active, max_beta,
        float(np.max(np.abs(repaired-corrected))), 1-quantile)
