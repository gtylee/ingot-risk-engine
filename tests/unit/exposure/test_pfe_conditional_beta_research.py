"""Conditional coefficient research invariants."""
from pathlib import Path
import sys

import numpy as np
import pytest


@pytest.fixture(scope="module")
def research():
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root))
    try:
        from scripts import research_pfe_conditional_beta
        yield research_pfe_conditional_beta
    finally:
        sys.path.remove(str(root))


@pytest.mark.parametrize("closeout", [False, True])
@pytest.mark.parametrize("importance", [False, True])
def test_state_interacted_controls_still_centered(research, closeout, importance):
    from scripts.research_pfe_variance_reduction import proxy_direction
    direction = proxy_direction(closeout=closeout)
    z, w = research.draw(rng=np.random.default_rng(9001), n=200_000,
                         direction=direction, importance=importance)
    features = research.conditional_features(z=z, weights=w, direction=direction,
                                            closeout=closeout)
    se = features.std(axis=0, ddof=1)/np.sqrt(len(z))
    assert np.all(np.abs(features.mean(axis=0)) < 4*se)


def test_conditional_crossfit_uses_every_price_and_no_fold_leakage(research, monkeypatch):
    from scripts.research_pfe_variance_reduction import proxy_direction
    exact = research.exact_exposure
    calls = []
    fits = []
    evaluates = []

    def fake_exact(*, z, closeout):
        calls.append(len(z))
        return np.arange(len(z), dtype=float)

    fit = research.fit_shrunk_beta
    evaluate = research.corrected_tail

    def tracked_fit(**kwargs):
        fits.append(set(kwargs["exposure"]))
        return fit(**kwargs)

    def tracked_evaluate(**kwargs):
        evaluates.append(set(kwargs["exposure"]))
        return evaluate(**kwargs)

    monkeypatch.setattr(research, "exact_exposure", fake_exact)
    monkeypatch.setattr(research, "fit_shrunk_beta", tracked_fit)
    monkeypatch.setattr(research, "corrected_tail", tracked_evaluate)
    out = research.conditional_trial(
        n=128, seed=9, closeout=True, direction=proxy_direction(closeout=True),
        grid=np.linspace(0, 160, 2001), importance=True,
    )
    assert out["exact_paths"] == 128 and calls == [128]
    assert len(fits) == len(evaluates) == 4
    for trained, evaluated in zip(fits, evaluates, strict=True):
        assert trained.isdisjoint(evaluated)
        assert trained|evaluated == set(range(128))
    assert set.union(*evaluates) == set(range(128))
    monkeypatch.setattr(research, "exact_exposure", exact)
