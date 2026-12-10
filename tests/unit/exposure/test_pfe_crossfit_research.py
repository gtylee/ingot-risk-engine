"""Probability and exact-price accounting for the extended PFE research."""
from pathlib import Path
import sys

import numpy as np
import pytest


@pytest.fixture(scope="module")
def research():
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root))
    try:
        from scripts import research_pfe_crossfit
        yield research_pfe_crossfit
    finally:
        sys.path.remove(str(root))


def test_gap_control_means_and_quadrature(research):
    for ramp in [False, True]:
        early = research.gap_proxy_expectation(ramp=ramp, order=32)
        fine = research.gap_proxy_expectation(ramp=ramp, order=64)
        assert early == pytest.approx(fine, abs=1e-8)
    from scripts.research_pfe_variance_reduction import proxy_direction
    direction = proxy_direction(closeout=True)
    z, w = research.draw(rng=np.random.default_rng(12301), n=100000,
                         direction=direction, importance=True)
    for kind in ("dynamic ramp", "dynamic digital",
                 "dynamic global ramp", "dynamic split ramp"):
        values = research.control_features(
            z=z, weights=w, direction=direction, kind=kind, closeout=True,
        )
        sigma = values.std(axis=0)/np.sqrt(len(z))
        assert np.all(np.abs(values.mean(axis=0)) < 4*sigma)


def test_crossfit_each_fold_excludes_own_exposure(research, monkeypatch):
    exposures = np.arange(12, dtype=float)
    fits, evaluations = [], []

    def fit(*, exposure, weights, features, grid):
        fits.append(set(exposure))
        return np.zeros((1, len(grid)))

    def evaluate(*, exposure, weights, features, beta, grid):
        evaluations.append(set(exposure))
        return np.ones(len(grid))*len(exposure)

    monkeypatch.setattr(research, "fit_beta", fit)
    monkeypatch.setattr(research, "corrected_tail", evaluate)
    out = research.crossfit_tail(exposure=exposures, weights=np.ones(12),
                                 features=np.ones((12, 1)), grid=np.arange(2), folds=4)
    assert len(fits) == len(evaluations) == 4
    for trained, evaluated in zip(fits, evaluations, strict=True):
        assert trained.isdisjoint(evaluated)
        assert trained | evaluated == set(exposures)
    assert set.union(*evaluations) == set(exposures)
    assert np.array_equal(out, [3, 3])


def test_crossfit_uses_all_prices_once(research, monkeypatch):
    from scripts.research_pfe_variance_reduction import proxy_direction
    real = research.exact_exposure
    seen = []

    def counted(*, z, closeout):
        seen.append(len(z))
        return real(z=z, closeout=closeout)

    monkeypatch.setattr(research, "exact_exposure", counted)
    out = research.trial(
        n=128, seed=123, closeout=True, direction=proxy_direction(closeout=True),
        grid=np.linspace(0, 40, 2001), kind="dynamic ramp", importance=True,
    )
    assert seen == [128]
    assert np.isfinite(out["isotonic"])


def test_isotonic_inversion_removes_spurious_tail_rebound(research):
    grid = np.array([0., 1., 2., 3., 4.])
    survival = np.array([.1, .015, .005, .015, 0.])
    first = research.invert(tail=survival, grid=grid, repair="first")
    iso = research.invert(tail=survival, grid=grid, repair="isotonic")
    upper = research.invert(tail=survival, grid=grid, repair="upper")
    assert first == pytest.approx(1.5)
    assert first <= iso <= upper
