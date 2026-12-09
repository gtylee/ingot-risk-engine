"""Check the research estimators' probability and exact-budget invariants."""
from pathlib import Path
import sys

import numpy as np
import pytest


@pytest.fixture(scope="module")
def research():
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root))
    try:
        from scripts import research_pfe_variance_reduction
        yield research_pfe_variance_reduction
    finally:
        sys.path.remove(str(root))


def test_normal_option_mean_and_importance_centering(research):
    assert research.normal_option_mean(strikes=np.array([0.]))[0] == pytest.approx(
        1/np.sqrt(2*np.pi), abs=1e-15,
    )
    direction = research.proxy_direction(closeout=False)
    z, weights = research.draw(
        rng=np.random.default_rng(121), n=200_000,
        direction=direction, importance=True,
    )
    assert np.all((weights > 0) & (weights <= 2))
    assert weights.mean() == pytest.approx(1., abs=.006)
    # Weighted tail and both controls are centered under Q, not proposal.
    assert np.mean(weights*(z @ direction > 2.326347874)) == pytest.approx(.01, abs=.0004)
    features = research.controls(z=z, weights=weights, direction=direction, kind="both")
    np.testing.assert_allclose(features.mean(axis=0), 0., rtol=0, atol=.0015)


def test_order_statistic_and_survival_tail_sums(research):
    x = np.array([1., 3., 0., 2., 3.])
    w = np.array([1., 2., 3., 4., 5.])
    grid = np.array([0., 1., 2., 3., 4.])
    np.testing.assert_array_equal(
        research.tail_sums(exposure=x, values=w, grid=grid),
        [12., 11., 7., 0., 0.],
    )
    result = research.quantile(exposure=x, weights=np.ones(5), grid=grid, q=.6)
    assert result == 2.
    assert research.quantile(exposure=np.zeros(5), weights=np.ones(5), grid=grid) == 0.


@pytest.mark.parametrize("method", ["MC", "Option CV", "Digital CV", "IS", "IS + CV"])
def test_pilot_is_counted_against_same_exact_budget(research, method, monkeypatch):
    used = []
    real_exposure = research.exact_exposure

    def counted(*, z, closeout):
        used.append(len(z))
        return real_exposure(z=z, closeout=closeout)

    monkeypatch.setattr(research, "exact_exposure", counted)
    receipt = research.estimate(
        method=method, n=128, seed=1701, closeout=True,
        grid=np.linspace(start=0, stop=40, num=2001),
        direction=research.proxy_direction(closeout=True),
    )
    assert sum(used) == receipt["pilot"] + receipt["main"] == 128
    assert len(used) == (2 if receipt["pilot"] else 1)
    assert np.isfinite(receipt["PFE"])
