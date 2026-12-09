"""Diagnostics and alternative control designs for the PFE research notebook."""
from functools import lru_cache
from math import sqrt
from statistics import NormalDist
from time import perf_counter

import numpy as np

from scripts.benchmark_proxy_stratified_pfe import (
    CORRELATION, EXPOSURE_TIME, GAP, REMAINING, R, VOL, deltas,
)
from scripts.research_pfe_variance_reduction import (
    controls, draw, exact_exposure, fit_beta, normal_option_mean,
    normal_survival, tail_sums,
)

TAIL = NormalDist().inv_cdf(.99)
ROOT = np.array([[1., CORRELATION], [0., sqrt(1-CORRELATION**2)]])


def gap_proxy(*, z):
    """Dollar linearized gap with a state-dependent conditional normal law."""
    at_t = 100*np.exp(
        (R-.5*VOL**2)*EXPOSURE_TIME + VOL*sqrt(EXPOSURE_TIME)*(z[:, :2] @ ROOT)
    )
    # Jacobian in independent Brownian gap coordinates.
    loads = (deltas(spots=at_t, remaining=REMAINING)*at_t) @ ROOT.T
    loads *= VOL*sqrt(GAP)
    s = np.linalg.norm(loads, axis=1)
    p = np.sum(loads*z[:, 2:], axis=1)
    return p, s


@lru_cache(maxsize=16)
def gap_anchor():
    return float(gap_proxy(z=np.zeros((1, 4)))[1][0])


def gap_expected(*, scale, ramp):
    anchor = gap_anchor()
    scale = np.maximum(scale, 1e-100)
    if not ramp:
        return normal_survival(strikes=TAIL*anchor/scale)
    lo, hi = (TAIL-.25)*anchor, (TAIL+.25)*anchor
    return scale*(normal_option_mean(strikes=lo/scale)
                  - normal_option_mean(strikes=hi/scale))/(hi-lo)


@lru_cache(maxsize=16)
def gap_proxy_expectation(*, ramp, order=48):
    # Smooth conditional Gaussian integral over the two initial coordinates.
    # No exact mark; refinement is checked separately in the notebook.
    nodes, weights = np.polynomial.hermite.hermgauss(order)
    a, b = np.meshgrid(sqrt(2.)*nodes, sqrt(2.)*nodes, indexing="ij")
    z = np.zeros((order**2, 4))
    z[:, :2] = np.column_stack([a.ravel(), b.ravel()])
    s = gap_proxy(z=z)[1]
    return float((np.outer(weights, weights).ravel()/np.pi)
                 @ gap_expected(scale=s, ramp=ramp))


def control_features(*, z, weights, direction, kind, closeout):
    if kind in ("option", "digital", "both"):
        return controls(z=z, weights=weights, direction=direction, kind=kind)
    x = z@direction
    if kind == "single option":
        value = np.maximum(x-TAIL, 0.)
        mean = normal_option_mean(strikes=np.array([TAIL]))[0]
    elif kind == "single digital":
        value = (x>TAIL).astype(float)
        mean = .01
    elif kind == "ramp":
        lo, hi = TAIL-.25, TAIL+.25
        value = np.clip((x-lo)/(hi-lo), 0., 1.)
        a, b = normal_option_mean(strikes=np.array([lo, hi]))
        mean = (a-b)/(hi-lo)
    elif kind.startswith("dynamic"):
        if not closeout:
            raise ValueError("dynamic conditional gap requires closeout")
        p, s = gap_proxy(z=z)
        # Freeze USD strikes from the anchor linearisation (no realized marks).
        anchor = gap_anchor()
        strike = TAIL*anchor
        ramp = kind.endswith("ramp")
        if ramp:
            lo, hi = strike-.25*anchor, strike+.25*anchor
            value = np.clip((p-lo)/(hi-lo), 0., 1.)
        else:
            value = (p>strike).astype(float)
        mean = gap_expected(scale=s, ramp=ramp)
        if kind.startswith("dynamic global"):
            # Deterministic quadrature of smooth conditional expectation.
            return (weights*value-gap_proxy_expectation(ramp=ramp))[:, None]
        if kind.startswith("dynamic split"):
            # Two controls separate conditional residual from state-level variation.
            return np.column_stack([weights*(value-mean),
                                    weights*mean-gap_proxy_expectation(ramp=ramp)])
        # E_Q[value - E_Q[value|Z0]] = 0, including state-dependent scale.
        # Raw LR multiplies the *whole* conditionally centered expression.
        return (weights*(value-mean))[:, None]
    else:
        raise ValueError(kind)
    return (weights*value-mean)[:, None]


def corrected_tail(*, exposure, weights, features, beta, grid):
    return tail_sums(exposure=exposure, values=weights, grid=grid)/len(exposure) - features.mean(axis=0)@beta


def invert(*, tail, grid, repair, q=.99):
    tail = np.clip(tail, 0., 1.)
    if repair == "upper":
        tail = np.maximum.accumulate(tail[::-1])[::-1]
    elif repair == "first":
        # First crossing without monotone repair, diagnostic baseline only.
        pass
    elif repair == "isotonic":
        # Equal-grid-weight PAVA; pooled adjacent violating blocks.
        values = []
        lengths = []
        for value in tail:
            values.append(value)
            lengths.append(1)
            while len(values)>1 and values[-2] < values[-1]:
                n0, n1 = lengths[-2:]
                values[-2:] = [(n0*values[-2]+n1*values[-1])/(n0+n1)]
                lengths[-2:] = [n0+n1]
        tail = np.repeat(values, lengths)
    else:
        raise ValueError(repair)
    hits = np.flatnonzero(tail<=1-q)
    if not len(hits):
        raise ArithmeticError("threshold grid too short")
    i = hits[0]
    if i == 0:
        return float(grid[0])
    delta = tail[i-1]-tail[i]
    alpha = (tail[i-1]-(1-q))/delta if delta>0 else 1.
    return float(grid[i-1]+alpha*(grid[i]-grid[i-1]))


def crossfit_tail(*, exposure, weights, features, grid, folds=4):
    """Predict each fold with coefficients fitted exclusively on other folds."""
    n = len(exposure)
    if not 2<=folds<=n:
        raise ValueError("invalid fold count")
    result = np.zeros(len(grid))
    for fold in np.array_split(np.arange(n), folds):
        train = np.ones(n, dtype=bool)
        train[fold] = False
        beta = fit_beta(
            exposure=exposure[train], weights=weights[train],
            features=features[train], grid=grid,
        )
        result += len(fold)/n*corrected_tail(
            exposure=exposure[fold], weights=weights[fold],
            features=features[fold], beta=beta, grid=grid,
        )
    return result


def trial(*, n, seed, closeout, direction, grid, kind, importance, fit="cross",
          oracle_beta=None):
    """Return all three inversions for one pricing budget.

    'oracle' and 'oracle-discard' are ONLY independent-population diagnostics.
    'cold' fits on first quarter, discards it from estimation.
    """
    start = perf_counter()
    z, weights = draw(rng=np.random.default_rng(seed), n=n, direction=direction,
                      importance=importance)
    x = exact_exposure(z=z, closeout=closeout)
    feat = control_features(z=z, weights=weights, direction=direction,
                            kind=kind, closeout=closeout)
    if fit == "cross":
        tail = crossfit_tail(exposure=x, weights=weights, features=feat, grid=grid)
    else:
        pilot = max(48, n//4) if fit in ("cold", "oracle-discard") else 0
        if fit == "cold":
            beta = fit_beta(exposure=x[:pilot], weights=weights[:pilot],
                            features=feat[:pilot], grid=grid)
        elif fit in ("oracle", "oracle-discard"):
            beta = oracle_beta
        elif fit == "no-control":
            beta = np.zeros((feat.shape[1], len(grid)))
        else:
            raise ValueError(fit)
        tail = corrected_tail(exposure=x[pilot:], weights=weights[pilot:],
                              features=feat[pilot:], beta=beta, grid=grid)
    # Time the actual selected isotonic estimator, then run the diagnostic
    # inversion alternatives outside its timing.
    isotonic = invert(tail=tail, grid=grid, repair="isotonic")
    elapsed = perf_counter()-start
    return {
        "isotonic": isotonic,
        "upper": invert(tail=tail, grid=grid, repair="upper"),
        "first": invert(tail=tail, grid=grid, repair="first"),
        "seconds": elapsed,
    }


def oracle_diagnostics(*, n, seed, closeout, direction, grid, kind, importance,
                       reference):
    """Independent large-sample variance diagnosis; never candidate fitting."""
    z, weights = draw(rng=np.random.default_rng(seed), n=n, direction=direction,
                      importance=importance)
    exposure = exact_exposure(z=z, closeout=closeout)
    feat = control_features(z=z, weights=weights, direction=direction,
                            kind=kind, closeout=closeout)
    beta = fit_beta(exposure=exposure, weights=weights, features=feat, grid=grid)
    y = weights*(exposure>reference)
    y_beta = fit_beta(exposure=exposure, weights=weights, features=feat,
                      grid=np.array([reference]))
    residual = y-feat@y_beta[:, 0]
    return beta, {
        "tail_variance": float(y.var()),
        "residual_variance": float(residual.var()),
        "R2": float(1-residual.var()/y.var()),
        "largest_control_correlation": float(max(abs(np.corrcoef(y, f)[0, 1])
                                                 for f in feat.T)),
    }
