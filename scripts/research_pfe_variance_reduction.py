"""Research comparison of CDF control variates and exact likelihood ratios.

Uses the shared INGOT Black kernel in the existing synthetic option fixture.
All methods spend the same total number of exact path valuations per estimate.
No runtime API or pricing model changes.
"""
from math import erfc, sqrt
from statistics import NormalDist
from time import perf_counter

import numpy as np

from scripts.benchmark_proxy_stratified_pfe import (
    CORRELATION, EXPOSURE_TIME, GAP, REMAINING, R, VOL, deltas, mark,
)


def exact_exposure(*, z, closeout):
    """Risk-neutral paths in independent Brownian coordinates, USD marks."""
    root = np.array([[1., CORRELATION], [0., sqrt(1-CORRELATION**2)]])
    first, second = z[:, :2] @ root, z[:, 2:] @ root
    drift = R - .5 * VOL**2
    at_observation = 100 * np.exp(
        drift * EXPOSURE_TIME + VOL * sqrt(EXPOSURE_TIME) * first
    )
    before = mark(spots=at_observation, remaining=REMAINING)
    if not closeout:
        return np.maximum(before, 0.)
    at_closeout = at_observation * np.exp(
        drift * GAP + VOL * sqrt(GAP) * second
    )
    after = mark(spots=at_closeout, remaining=REMAINING-GAP)
    return np.maximum(after-before, 0.)


def proxy_direction(*, closeout):
    a = np.array([[1., CORRELATION], [0., sqrt(1-CORRELATION**2)]])
    delta = deltas(spots=np.array([[100., 100.]]), remaining=REMAINING)[0]
    direction = np.zeros(4)
    direction[2:] = a @ delta if closeout else 0.
    direction[:2] = a @ delta if not closeout else 0.
    return direction / np.linalg.norm(direction)


def draw(*, rng, n, direction, importance):
    """50/50 nominal + tilted Gaussian proposal, exact mixture LR."""
    z = rng.standard_normal((n, 4))
    if not importance:
        return z, np.ones(n)
    shift = 2.5
    tilted = rng.random(n) < .5
    z[tilted] += shift * direction
    log_ratio = shift * (z @ direction) - .5 * shift**2
    weight = np.exp(-np.logaddexp(0., log_ratio)) * 2.
    return z, weight


def normal_survival(*, strikes):
    return np.array([.5*erfc(float(k)/sqrt(2.)) for k in strikes])


def normal_option_mean(*, strikes):
    return np.exp(-.5*strikes**2)/sqrt(2*np.pi) - strikes*normal_survival(strikes=strikes)


def controls(*, z, weights, direction, kind):
    """Controls are centred under target Q, not under the proposal."""
    x = z @ direction
    if kind == "option":
        strikes = np.array([1., 2., 2.5])
        values = np.maximum(x[:, None]-strikes, 0.)
        means = normal_option_mean(strikes=strikes)
    elif kind == "digital":
        strikes = np.array([NormalDist().inv_cdf(q) for q in (.95, .98, .99)])
        values = (x[:, None] > strikes).astype(float)
        means = normal_survival(strikes=strikes)
    elif kind == "both":
        a = controls(z=z, weights=weights, direction=direction, kind="option")
        b = controls(z=z, weights=weights, direction=direction, kind="digital")
        return np.column_stack([a, b])
    else:
        raise ValueError("unknown control kind")
    # E_proposal[w h(Z)] = E_Q[h(Z)]. DO NOT self-normalize weights.
    return weights[:, None]*values-means


def tail_sums(*, exposure, values, grid):
    """Sum values over X>x for every threshold without N x grid array."""
    order = np.argsort(exposure)
    locations = np.searchsorted(exposure[order], grid, side="right")
    ordered = values[order]
    zero = np.zeros((1,) + ordered.shape[1:])
    cumulative = np.concatenate([zero, np.cumsum(ordered, axis=0)], axis=0)
    return cumulative[-1]-cumulative[locations]


def fit_beta(*, exposure, weights, features, grid):
    # Per-threshold OLS via a covariance identity; small ridge stabilises
    # nearly collinear tail controls. Pilot never contributes to estimator.
    centred = features-features.mean(axis=0)
    covariance = centred.T @ centred / len(exposure)
    ridge = max(np.trace(covariance)/len(covariance)*1e-4, 1e-12)
    cross = tail_sums(
        exposure=exposure, values=weights[:, None]*centred, grid=grid,
    ) / len(exposure)
    return np.linalg.solve(covariance+ridge*np.eye(len(covariance)), cross.T)


def quantile(*, exposure, weights, grid, beta=None, features=None, q=.99):
    if beta is None:
        # Exact unnormalised weighted survival at arbitrary sample values;
        # ordinary MC is exactly the empirical ceil(q*N) order statistic.
        order = np.argsort(exposure)
        x = exposure[order]
        survival = np.cumsum(weights[order][::-1])[::-1]-weights[order]
        hits = np.flatnonzero(survival/len(x) <= 1-q + 1e-14)
        return float(x[hits[0]])
    tail = tail_sums(exposure=exposure, values=weights, grid=grid)/len(exposure)
    tail -= features.mean(axis=0) @ beta
    # Sample noise may violate monotonicity; conservative upper envelope.
    # This is a finite-sample biased inversion, not an unbiased quantile.
    tail = np.maximum.accumulate(np.clip(tail, 0., 1.)[::-1])[::-1]
    hits = np.flatnonzero(tail <= 1-q)
    if not len(hits):
        raise ArithmeticError("predeclared quantile grid too short")
    j = hits[0]
    if j == 0:
        return float(grid[0])
    dy = tail[j-1]-tail[j]
    alpha = (tail[j-1]-(1-q))/dy if dy > 0 else 1.
    return float(grid[j-1] + alpha*(grid[j]-grid[j-1]))


def estimate(*, n, seed, closeout, method, grid, direction, q=.99):
    """Each replicate uses n exact path valuations, including pilot."""
    start = perf_counter()
    rng = np.random.default_rng(seed)
    importance = method.startswith("IS")
    kind = {"Option CV": "option", "Digital CV": "digital",
            "IS + CV": "both"}.get(method)
    pilot = max(48, n//4) if kind else 0
    beta = None
    if pilot:
        z, weights = draw(
            rng=rng, n=pilot, direction=direction, importance=importance,
        )
        x = exact_exposure(z=z, closeout=closeout)
        features = controls(z=z, weights=weights, direction=direction, kind=kind)
        beta = fit_beta(exposure=x, weights=weights, features=features, grid=grid)
    z, weights = draw(
        rng=rng, n=n-pilot, direction=direction, importance=importance,
    )
    x = exact_exposure(z=z, closeout=closeout)
    features = controls(
        z=z, weights=weights, direction=direction, kind=kind,
    ) if kind else None
    pfe = quantile(exposure=x, weights=weights, grid=grid, beta=beta,
                   features=features, q=q)
    return {"PFE": pfe, "pilot": pilot, "main": n-pilot,
            "seconds": perf_counter()-start,
            "ESS": float(weights.sum()**2/(weights@weights))}


def prepare_pilot(*, n, seed, closeout, direction, grid, importance, kind):
    """Optional shared fit: charge pilot once, then reuse only on same book/model."""
    start = perf_counter()
    z, weights = draw(rng=np.random.default_rng(seed), n=n, direction=direction,
                      importance=importance)
    x = exact_exposure(z=z, closeout=closeout)
    features = controls(z=z, weights=weights, direction=direction, kind=kind)
    return fit_beta(exposure=x, weights=weights, features=features, grid=grid), perf_counter()-start


def estimate_frozen(*, n, seed, closeout, direction, grid, importance, kind, beta):
    start = perf_counter()
    z, weights = draw(rng=np.random.default_rng(seed), n=n, direction=direction,
                      importance=importance)
    x = exact_exposure(z=z, closeout=closeout)
    features = controls(z=z, weights=weights, direction=direction, kind=kind)
    result = quantile(exposure=x, weights=weights, grid=grid, beta=beta,
                      features=features)
    return result, perf_counter()-start
