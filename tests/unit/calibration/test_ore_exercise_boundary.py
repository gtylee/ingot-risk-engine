"""Independent checks on the named source calibration numerical policy."""
from math import exp

import pytest
import QuantLib as ql

from ingot.calibration.lgm.ore_exercise_boundary import (
    OreExerciseBoundaryPolicy, _BoundaryUnavailable, ore_exercise_boundary,
    solve_ore_calibration_alpha,
)
from ingot.calibration.lgm.pro_rata import _ProRataPricingTerms, _price_from_terms


def _fit(price, *, seed=0.01, market=0.03, cap=0.5):
    return solve_ore_calibration_alpha(
        price, market_premium=market,
        policy=OreExerciseBoundaryPolicy(initial_alpha=seed, bootstrap_tolerance=1e-4),
        max_alpha=cap, bracket_steps=64,
    )


def test_selected_exercise_root_and_price_match_native_quantlib_stepping():
    terms = _ProRataPricingTerms(
        1.0, (.05, .2, .8, 1.4), (1.1, .002, 2.7, .4), 1.35, True,
    )
    variance = 0.03

    def objective(state):
        return sum(c * exp(-h * state - h*h*variance/2.0)
                   for c, h in zip(terms.coefficients, terms.loadings)) - terms.constant

    native = ql.Brent().solve(objective, 1e-6, 0., 0.01)
    assert ore_exercise_boundary(objective) == native
    ordinary = _price_from_terms(terms, variance)
    source_price = _price_from_terms(terms, variance, exercise_boundary=ore_exercise_boundary)
    expected = _price_from_terms(terms, variance, exercise_boundary=lambda _: native)
    assert source_price == expected
    # The optional policy must be observable rather than relabel the generic fit.
    assert 0 < abs(source_price - ordinary) < 1e-10


@pytest.mark.parametrize("seed", [1e-300, 0.01, 1e300])
def test_source_seed_neither_bounds_alpha_nor_overflows(seed):
    expected = 0.013
    assert _fit(lambda x: x*x, market=expected**2, seed=seed) == pytest.approx(
        expected, abs=1e-15, rel=0)


def test_same_helper_unavailable_at_far_trial_does_not_change_pricing_objective():
    calls = []

    def price(alpha):
        calls.append(alpha)
        if alpha > 0.08:
            raise _BoundaryUnavailable("trial outside this helper's exercise domain")
        return 10 * alpha**2

    assert _fit(price, market=0.022, seed=1e300) == pytest.approx(
        (0.022 / 10)**0.5, abs=1e-15, rel=0)
    assert any(alpha > 0.08 for alpha in calls)
    assert price(calls[-1]) == pytest.approx(0.022, abs=1e-15, rel=0)
    with pytest.raises(ValueError, match="unbracketed"):
        _fit(price, market=0.07, seed=1e300)


def test_relative_price_domain_rejects_zero_and_no_bracket_not_intrinsic():
    with pytest.raises(ValueError, match="positive market premium"):
        _fit(lambda x: x, market=0)
    assert _fit(lambda x: 0.1 + x, market=0.1) == 0
    with pytest.raises(ValueError, match="below the zero-increment"):
        _fit(lambda x: 0.1 + x, market=0.09)
    with pytest.raises(ValueError, match="unbracketed"):
        _fit(lambda x: x, market=1.0)
    with pytest.raises(ValueError, match="positive source alpha seed"):
        _fit(lambda x: x, seed=0)


def test_unrelated_callback_errors_are_not_a_fallback():
    def price(alpha):
        raise RuntimeError(f"unexpected callback failure at {alpha}")

    with pytest.raises(RuntimeError, match="unexpected callback"):
        _fit(price)
