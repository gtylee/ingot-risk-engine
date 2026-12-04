from datetime import date

import numpy as np
import pytest

from ingot.simulation import (LGM1F, LGMParams, MultiCcyLgmParams,
                              SimulationConfig, SimulationGrid,
                              build_process_time_grid, simulate)


class FlatCurve:
    def __init__(self, rate): self.rate = rate
    def discount(self, t): return np.exp(-self.rate * t)
    def instantaneous_forward(self, t): return self.rate


def grid(times=(0., .5, 1.)):
    return SimulationGrid((date(2025, 1, 1), date(2025, 7, 1), date(2026, 1, 1)), times)


def test_lgm_transition_analytic_moments_and_covariance():
    model = LGM1F(LGMParams.constant(.2, .03))
    p = MultiCcyLgmParams({"USD": model.params}, {}, ((1.,),))
    paths = simulate(p, {"USD": FlatCurve(.04)}, {}, grid(), SimulationConfig(60_000, 12))
    x = paths.rate_states["USD"]
    assert abs(x[1].mean()) < .002
    assert abs(x[1].var() - model.zeta(.5)) < .0005
    assert abs(np.cov(x[1], x[2], ddof=0)[0, 1] - model.zeta(.5)) < .0005


def test_seeded_rng_reproducibility_and_antithetic_sequence():
    p = MultiCcyLgmParams({"USD": LGMParams.constant(.2, 0)}, {}, ((1.,),))
    cfg = SimulationConfig(8, 42, "MT19937")
    a = simulate(p, {"USD": FlatCurve(.01)}, {}, grid(), cfg)
    b = simulate(p, {"USD": FlatCurve(.01)}, {}, grid(), cfg)
    np.testing.assert_array_equal(a.rate_states["USD"], b.rate_states["USD"])
    anti = simulate(p, {"USD": FlatCurve(.01)}, {}, grid(), SimulationConfig(8, 42, antithetic=True))
    np.testing.assert_allclose(anti.rate_states["USD"][1, :4] + anti.rate_states["USD"][1, 4:], 0)


def test_pcg64_draw_sequence_matches_reference_transition_order():
    params = LGMParams.constant(.2, 0)
    sim_grid = grid()
    seed, paths = 19, 5
    result = simulate(MultiCcyLgmParams({"USD": params}, {}, ((1.,),)),
                      {"USD": FlatCurve(.01)}, {}, sim_grid,
                      SimulationConfig(paths, seed))
    rng = np.random.default_rng(seed)
    expected = np.zeros((len(sim_grid.model_times), paths))
    for i, (t0, t1) in enumerate(zip(sim_grid.model_times, sim_grid.model_times[1:])):
        expected[i + 1] = expected[i] + .2*np.sqrt(t1-t0)*rng.standard_normal(paths)
    np.testing.assert_array_equal(result.rate_states["USD"], expected)


def test_conditional_bond_and_numeraire_consistency():
    curve = FlatCurve(.025)
    model = LGM1F(LGMParams.constant(.01, .04, shift=.2, scaling=1.1))
    x = np.array([-.02, 0, .03])
    bond = model.conditional_bond(.5, 2., x, curve)
    expected = curve.discount(2.)/curve.discount(.5) * np.exp(-(model.H(2)-model.H(.5))*x - .5*(model.H(2)**2-model.H(.5)**2)*model.zeta(.5))
    np.testing.assert_allclose(bond, expected)
    np.testing.assert_allclose(model.numeraire(.5, x, curve) * curve.discount(.5), np.exp(model.H(.5)*x + .5*model.H(.5)**2*model.zeta(.5)))


def test_zero_vol_fx_carry_uses_explicit_forwards():
    params = MultiCcyLgmParams({"EUR": LGMParams.constant(0, 0), "USD": LGMParams.constant(0, 0)}, {"EUR/USD": ((), (0.,))}, ((1,0,0),(0,1,0),(0,0,1)))
    paths = simulate(params, {"EUR": FlatCurve(.02), "USD": FlatCurve(.05)}, {"EUR/USD": 1.1}, grid(), SimulationConfig(3, 1))
    expected = 1.1*np.exp((.05-.02)*np.asarray(grid().model_times))
    np.testing.assert_allclose(paths.fx_spots["EUR/USD"][:, 0], expected)


def test_invalid_correlation_fails_closed():
    with pytest.raises(ValueError, match="positive semidefinite"):
        MultiCcyLgmParams({"USD": LGMParams.constant(.1, 0), "EUR": LGMParams.constant(.1, 0)}, {}, ((1., 1.1), (1.1, 1.)))


def test_grid_clocks_are_independent_and_validated():
    g = grid((0., .4, 1.2))
    assert g.calendar_dates[1] == date(2025, 7, 1)
    assert g.model_times[1] == .4
    with pytest.raises(ValueError, match="strictly increasing"):
        SimulationGrid((date(2025,1,1),date(2025,7,1)), (0.,0.))


def test_process_grid_refines_while_preserving_mandatory_times():
    times = build_process_time_grid((.5, 1.), 4)
    assert times[0] == 0
    assert .5 in times and 1. in times
    assert np.all(np.diff(times) > 0)
