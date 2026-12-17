"""Gaussian normalized factor and clipped equity tranche loss checks."""
from math import exp, pi, sqrt

import pytest

from ingot.credit.tranche_bucketing import GaussianTrancheBuckets, expected_equity_tranche_loss


def test_single_name_beyond_detachment_preserves_configured_midpoint_mass():
    spec = GaussianTrancheBuckets(0., -4., 4., 32, 40, 100.)
    delta = (spec.factor_max - spec.factor_min) / spec.steps
    weight = sum(delta * exp(-.5*(spec.factor_min+(j+.5)*delta)**2)/sqrt(2*pi)
                 for j in range(spec.steps))
    expected = 100 * (1 - .8 * weight)
    assert expected_equity_tranche_loss(spec, (.2,), ((200., 250., 500.),), ((.35,.3,.35),)) == pytest.approx(expected)


def test_invalid_recovery_priority_and_weights_fail_closed():
    spec = GaussianTrancheBuckets(.3, -5, 5, 64, 124, 300.)
    with pytest.raises(ValueError, match="loss-state"):
        expected_equity_tranche_loss(spec, (.1,), ((100., 90.),), ((.5, .5),))
    with pytest.raises(ValueError, match="loss-state"):
        expected_equity_tranche_loss(spec, (.1,), ((90., 100.),), ((.5, .4),))


def test_coarse_midpoint_grid_cannot_create_negative_tranche_loss():
    with pytest.raises(ValueError, match="invalid probability mass"):
        GaussianTrancheBuckets(0., -5., 5., 1, 40, 100.)
