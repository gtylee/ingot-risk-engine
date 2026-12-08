"""Independent Gaussian-martingale checks of native LGM FD rollback."""
import numpy as np
import pytest

from ingot.scenario_pricing.lgm_fd import LgmFDSolver
from ingot.simulation.lgm import LGM1F, LGMParams


def test_fixed_quantile_mesher_and_douglas_rollback():
    model = LGM1F(LGMParams((), (.02,), (), (.03,)))
    solver = LgmFDSolver(model, 20., 64, 24, 1e-4)
    nodes = solver.state(1.)
    np.testing.assert_array_equal(nodes, solver.state(0.))
    np.testing.assert_allclose(nodes, -nodes[::-1], atol=1e-14)
    assert np.all(np.diff(nodes) > 0.)
    values = np.stack([np.ones_like(nodes), nodes, nodes**2])
    result = solver.rollback(values, 1., .5)
    np.testing.assert_allclose(result[0], 1., atol=1e-12)
    np.testing.assert_allclose(result[1], nodes, atol=1e-12)
    # Away from the far field boundaries, the quadratic heat solution is
    # x^2 + variance increment, an independent Gaussian expectation.
    middle = slice(18,46)
    np.testing.assert_allclose(result[2,middle],
        nodes[middle]**2 + model.zeta(1.)-model.zeta(.5), atol=2e-8, rtol=0.)
    initial = solver.rollback(values,1.,0.)
    np.testing.assert_allclose(initial[0],1.,atol=1e-12)
    np.testing.assert_allclose(initial[1],0.,atol=1e-12)
    np.testing.assert_allclose(initial[2], model.zeta(1.),atol=2e-8,rtol=0.)
    with pytest.raises(ValueError, match="ordered"):
        solver.rollback(values,0.,1.)
