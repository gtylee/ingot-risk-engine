"""State-dependent control coefficients with held-out-fold evaluation."""
from time import perf_counter
from math import sqrt

import numpy as np

from scripts.research_pfe_crossfit import (
    control_features, corrected_tail, gap_anchor, gap_proxy, invert,
)
from scripts.research_pfe_variance_reduction import (
    draw, exact_exposure, tail_sums,
)


def state_basis(*, z, direction, closeout):
    """Predetermined state orthogonal to the control innovation under Q.

    Ordinary: orthogonal Brownian coordinate (independent of score and tilt).
    Gap: earlier-state log dollar-delta scale (gap increments independent).
    Fixed scaling and clipping are not fitted using exact marks.
    """
    if closeout:
        _, scale = gap_proxy(z=z)
        state = np.log(np.maximum(scale, 1e-100)/gap_anchor())/.25
    else:
        other = np.array([-direction[1], direction[0]])
        state = z[:, :2]@other
    return np.column_stack([np.ones(len(z)), np.clip(state, -3., 3.)])


def conditional_features(*, z, weights, direction, closeout):
    kind = "dynamic ramp" if closeout else "ramp"
    control = control_features(z=z, weights=weights, direction=direction,
                               kind=kind, closeout=closeout)
    return control*state_basis(z=z, direction=direction, closeout=closeout)


def fit_shrunk_beta(*, exposure, weights, features, grid, slope_penalty):
    """Fit threshold-wise beta(s)=b0+b1*s via ridge regression.

    Since the state is independent of the ordinary control innovation, and
    the dynamic-gap control is centered conditional on the prior state,
    every feature has mean zero in the target law. The IS LR is applied
    exactly as in the scalar baseline. Shrink the slope towards zero.
    """
    centred = features-features.mean(axis=0)
    covariance = centred.T@centred/len(exposure)
    ridge = np.maximum(np.diag(covariance), 1e-12)*np.array([1e-4, slope_penalty])
    cross = tail_sums(exposure=exposure, values=weights[:, None]*centred,
                      grid=grid)/len(exposure)
    return np.linalg.solve(covariance+np.diag(ridge), cross.T)


def conditional_tail(*, exposure, weights, features, grid, slope_penalty=.5, folds=4):
    n = len(exposure)
    if not 2 <= folds <= n:
        raise ValueError("invalid fold count")
    result = np.zeros(len(grid))
    for fold in np.array_split(np.arange(n), folds):
        train = np.ones(n, dtype=bool)
        train[fold] = False
        beta = fit_shrunk_beta(exposure=exposure[train], weights=weights[train],
                               features=features[train], grid=grid,
                               slope_penalty=slope_penalty)
        result += len(fold)/n*corrected_tail(
            exposure=exposure[fold], weights=weights[fold],
            features=features[fold], beta=beta, grid=grid,
        )
    return result


def conditional_trial(*, n, seed, closeout, direction, grid, importance,
                      slope_penalty=.5):
    start = perf_counter()
    z, weights = draw(rng=np.random.default_rng(seed), n=n, direction=direction,
                      importance=importance)
    exposure = exact_exposure(z=z, closeout=closeout)
    features = conditional_features(z=z, weights=weights, direction=direction,
                                    closeout=closeout)
    tail = conditional_tail(exposure=exposure, weights=weights,
                            features=features, grid=grid,
                            slope_penalty=slope_penalty)
    result = invert(tail=tail, grid=grid, repair="isotonic")
    return {"isotonic": result, "seconds": perf_counter()-start, "exact_paths": n}


def compare():
    """Run fixed-design validation; no oracle coefficients or tuned penalties."""
    from scripts.research_pfe_crossfit import trial
    from scripts.research_pfe_variance_reduction import proxy_direction

    rows = []
    for closeout in (False, True):
        direction = proxy_direction(closeout=closeout)
        grid = np.linspace(0, 40 if closeout else 100, 2001)
        reference_exposure = np.concatenate([
            exact_exposure(
                z=np.random.default_rng(seed).standard_normal((500_000, 4)),
                closeout=closeout,
            )
            for seed in (912031, 912032)
        ])
        reference = np.quantile(reference_exposure, .99, method="inverted_cdf")
        kind = "dynamic ramp" if closeout else "ramp"
        for importance in (False, True):
            for n in (128, 512, 2048):
                all_results = {"global": [], "conditional": []}
                for seed in range(88100, 88164):
                    global_result = trial(
                        n=n, seed=seed, closeout=closeout, direction=direction,
                        grid=grid, kind=kind, importance=importance,
                    )
                    local_result = conditional_trial(
                        n=n, seed=seed, closeout=closeout, direction=direction,
                        grid=grid, importance=importance, slope_penalty=.5,
                    )
                    for key, result in (("global", global_result), ("conditional", local_result)):
                        all_results[key].append((
                            100*(result["isotonic"]/reference-1), result["seconds"],
                        ))
                eg = np.asarray(all_results["global"])
                el = np.asarray(all_results["conditional"])
                delta_sq = el[:, 0]**2-eg[:, 0]**2
                # Paired squared-error uncertainty across independent seeds.
                row = {
                    "case": "gap" if closeout else "ordinary",
                    "proposal": "IS" if importance else "MC",
                    "paths": n,
                    "global_rmse": float(np.sqrt(np.mean(eg[:, 0]**2))),
                    "local_rmse": float(np.sqrt(np.mean(el[:, 0]**2))),
                    "global_bias": float(eg[:, 0].mean()),
                    "local_bias": float(el[:, 0].mean()),
                    "global_ms": float(1000*eg[:, 1].mean()),
                    "local_ms": float(1000*el[:, 1].mean()),
                    "paired_delta_mse": float(delta_sq.mean()),
                    "paired_delta_mse_se": float(delta_sq.std(ddof=1)/sqrt(len(delta_sq))),
                }
                rows.append(row)
    return rows


if __name__ == "__main__":
    import json
    print(json.dumps(compare(), indent=2))
