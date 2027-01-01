from datetime import date

import numpy as np
import pytest

from ingot.simulation import (LGM1F, LGMParams, MultiCcyLgmParams,
                              SimulationConfig, SimulationGrid,
                              build_process_time_grid, simulate)


class FlatCurve:
    reference_date = date(2025, 1, 1)
    day_counter = "ACT/365F"
    interpolation = "flat-rate"
    horizon = 2.0
    provenance = "unit-test-flat-curve"
    extrapolation_policy = "flat-forward"
    def __init__(self, rate): self.rate = rate
    def discount(self, t): return np.exp(-self.rate * t)
    def instantaneous_forward(self, t): return self.rate


def grid(times=(0., .5, 1.)):
    return SimulationGrid((date(2025, 1, 1), date(2025, 7, 1), date(2026, 1, 1)), times)


def test_lgm_transition_analytic_moments_and_covariance():
    model = LGM1F(LGMParams.constant(.2, .03))
    p = MultiCcyLgmParams({"USD": model.params}, {}, ((1.,),))
    paths = simulate(p, {"USD": FlatCurve(.04)}, {}, grid(), SimulationConfig(60_000, 12, "USD", "USD", "LGM"))
    x = paths.rate_states["USD"]
    assert abs(x[1].mean()) < .002
    assert abs(x[1].var() - model.zeta(.5)) < .0005
    assert abs(np.cov(x[1], x[2], ddof=0)[0, 1] - model.zeta(.5)) < .0005


def test_seeded_rng_reproducibility_and_antithetic_sequence():
    p = MultiCcyLgmParams({"USD": LGMParams.constant(.2, 0)}, {}, ((1.,),))
    cfg = SimulationConfig(8, 42, "USD", "USD", "LGM", "MT19937")
    a = simulate(p, {"USD": FlatCurve(.01)}, {}, grid(), cfg)
    b = simulate(p, {"USD": FlatCurve(.01)}, {}, grid(), cfg)
    np.testing.assert_array_equal(a.rate_states["USD"], b.rate_states["USD"])
    anti = simulate(p, {"USD": FlatCurve(.01)}, {}, grid(), SimulationConfig(8, 42, "USD", "USD", "LGM", antithetic=True))
    np.testing.assert_allclose(anti.rate_states["USD"][1, :4] + anti.rate_states["USD"][1, 4:], 0)


def test_pcg64_draw_sequence_matches_reference_transition_order():
    params = LGMParams.constant(.2, 0)
    sim_grid = grid()
    seed, paths = 19, 5
    result = simulate(MultiCcyLgmParams({"USD": params}, {}, ((1.,),)),
                      {"USD": FlatCurve(.01)}, {}, sim_grid,
                      SimulationConfig(paths, seed, "USD", "USD", "LGM"))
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
    paths = simulate(params, {"EUR": FlatCurve(.02), "USD": FlatCurve(.05)}, {"EUR/USD": 1.1}, grid(), SimulationConfig(3, 1, "USD", "USD", "QUOTE_CURRENCY"))
    expected = 1.1*np.exp((.05-.02)*np.asarray(grid().model_times))
    np.testing.assert_allclose(paths.fx_spots["EUR/USD"][:, 0], expected)
    with pytest.raises(ValueError, match="positive initial spot"):
        simulate(params, {"EUR": FlatCurve(.02), "USD": FlatCurve(.05)},
                 {"EUR/USD": 0.0}, grid(),
                 SimulationConfig(3, 1, "USD", "USD", "QUOTE_CURRENCY"))


def test_invalid_correlation_fails_closed():
    with pytest.raises(ValueError, match="positive semidefinite"):
        MultiCcyLgmParams({"USD": LGMParams.constant(.1, 0), "EUR": LGMParams.constant(.1, 0)}, {}, ((1., 1.1), (1.1, 1.)))


def test_stochastic_cross_currency_ir_fx_fails_closed():
    params = MultiCcyLgmParams({"EUR": LGMParams.constant(.01, 0), "USD": LGMParams.constant(0, 0)},
                               {"EUR/USD": ((), (.1,))}, ((1,0,0),(0,1,0),(0,0,1)))
    with pytest.raises(ValueError, match="stochastic multi-currency IR/FX"):
        simulate(params, {"EUR": FlatCurve(.02), "USD": FlatCurve(.04)}, {"EUR/USD": 1.1}, grid(),
                 SimulationConfig(4, 1, "USD", "USD", "QUOTE_CURRENCY"))


def test_non_proportional_volatility_covariance_uses_union_of_knots():
    from ingot.simulation import _integrated_covariance
    first = LGMParams((.5,), (.2, .0), (), (0.,))
    second = LGMParams((.5,), (0., .3), (), (0.,))
    assert _integrated_covariance(first, second, 0., 1., .8) == 0.
    first = LGMParams((.25,), (.2, .4), (), (0.,))
    second = LGMParams((.75,), (.1, .3), (), (0.,))
    expected = .8*(.2*.1*.25 + .4*.1*.5 + .4*.3*.25)
    assert _integrated_covariance(first, second, 0., 1., .8) == pytest.approx(expected)


def test_fx_volatility_knots_are_split_and_measure_metadata_is_explicit():
    params = MultiCcyLgmParams({"EUR": LGMParams.constant(0, 0), "USD": LGMParams.constant(0, 0)},
                              {"EUR/USD": ((.5,), (.1, .3))}, ((1,0,0),(0,1,0),(0,0,1)))
    wide_grid = SimulationGrid((date(2025,1,1), date(2026,1,1)), (0., 1.), "ACT/365F")
    result = simulate(params, {"EUR": FlatCurve(.02), "USD": FlatCurve(.05)}, {"EUR/USD": 1.1}, wide_grid,
                      SimulationConfig(50_000, 7, "USD", "USD", "QUOTE_CURRENCY"))
    expected_mean = 1.1*np.exp(.03)
    assert result.fx_spots["EUR/USD"].shape == (2, 50_000)
    assert result.path_ids == tuple(range(50_000))
    assert result.base_currency == result.measure_currency == "USD"
    assert result.measure == "QUOTE_CURRENCY"
    assert np.mean(result.fx_spots["EUR/USD"][1]) == pytest.approx(expected_mean, abs=.006)


def test_numeraires_are_pathwise_normalized_at_time_zero():
    params = MultiCcyLgmParams({"USD": LGMParams.constant(.2, .01, shift=.3)}, {}, ((1.,),))
    result = simulate(params, {"USD": FlatCurve(.02)}, {}, grid(),
                      SimulationConfig(4, 3, "USD", "USD", "LGM"))
    np.testing.assert_array_equal(result.numeraires["USD"][0], np.ones(4))
    np.testing.assert_allclose([result.rate_states["USD"][0, 0]], [0.0])
    assert result.identity.path_ids == tuple(range(4))
    with pytest.raises(ValueError, match="zero initial"):
        simulate(params, {"USD": FlatCurve(.02)}, {}, grid(),
                 SimulationConfig(4, 3, "USD", "USD", "LGM"), {"USD": .5})


def test_fresh_simulation_requires_normalized_initial_curve():
    class BadCurve(FlatCurve):
        def discount(self, t):
            return 1.01*np.exp(-self.rate*t)
    params = MultiCcyLgmParams({"USD": LGMParams.constant(.2, .01)}, {}, ((1.,),))
    with pytest.raises(ValueError, match=r"P0\(0\)=1"):
        simulate(params, {"USD": BadCurve(.02)}, {}, grid(),
                 SimulationConfig(4, 3, "USD", "USD", "LGM"))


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


def test_piecewise_lgm_uses_ordered_segments_at_knots_and_beyond_last():
    from math import exp
    from ingot.simulation.lgm_coordinates import effective_alpha

    params = LGMParams((.25, .75), (.2, .1, .3), (.5, 1.), (0., -.02, .03), .4, 1.2)
    model = LGM1F(params)
    assert model.H(0.) == .4 and model.zeta(0.) == 0.
    assert model.H(.5) == .4 + 1.2 * .5
    assert model.zeta(.75) == (.2**2 * .25 + .1**2 * .5) / 1.2**2
    assert effective_alpha(params, np.nextafter(.75, 0.)) == .1 / 1.2
    assert effective_alpha(params, .75) == .3 / 1.2
    assert model.zeta(2.) == (.2**2 * .25 + .1**2 * .5 + .3**2 * 1.25) / 1.2**2
    loading = .5 + np.expm1(.01) / .02 - exp(.01) * np.expm1(-.03) / .03
    assert model.H(2.) == pytest.approx(.4 + 1.2 * loading, abs=1e-15)


def test_legendre_coordinates_are_shared_by_order_and_read_only():
    from ingot.simulation.gaussian_integrals import gauss_legendre_rule

    rule = gauss_legendre_rule(64)
    assert gauss_legendre_rule(32)[0].size == 32
    assert gauss_legendre_rule(64) is rule
    for values, reference in zip(rule, np.polynomial.legendre.leggauss(64), strict=True):
        np.testing.assert_array_equal(values, reference)
        assert not values.flags.writeable
