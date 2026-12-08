"""Independent positive-integral references across the normal option tail."""
from math import exp, log, pi, sqrt

import numpy as np
import pytest

from ingot.calibration.lgm.swaption import bachelier_price
from ingot.products.capfloor import bachelier_optionlet_unit_value
from ingot.products.normal_option import bachelier_unit_value


# Fixed Gauss-Legendre quadrature for an independent, smooth positive integral.
# The omitted tail is bounded by integral_64^inf y exp(-y) dy < 1.1e-26.
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(96)
_Y = 32 * (_NODES + 1)
_W = 32 * _WEIGHTS


def _positive_integral(x, sigma):
    integral = np.dot(_W, _Y * np.exp(-_Y - _Y * _Y / (2 * x * x)))
    return exp(log(sigma) - x * x / 2 - log(sqrt(2 * pi)) - 2 * log(x)) * integral


@pytest.mark.parametrize("x", [5., 7.5, 8., 8.3, 10., 11.999, 12., 12.001, 20., 30., 37.])
@pytest.mark.parametrize("call", [True, False])
def test_otm_value_matches_positive_integral(x, call):
    strike, stddev = -.02, .001
    forward = strike + (-x if call else x) * stddev
    exact_x = abs(forward - strike) / stddev
    expected = _positive_integral(exact_x, stddev)
    assert expected > 0
    # Scalar and vector paths are independent implementations of one kernel.
    scalar = bachelier_optionlet_unit_value(forward, strike, stddev, call)
    vector = bachelier_optionlet_unit_value(np.array([forward, strike]), strike, stddev, call)
    assert scalar == pytest.approx(expected, rel=2e-11, abs=0)
    assert vector[0] == pytest.approx(expected, rel=2e-11, abs=0)
    assert bachelier_price(forward, strike, stddev, 1., 2., payer=call) == pytest.approx(
        2 * expected, rel=2e-11, abs=0)


def test_tail_sign_regressions_and_put_call_parity():
    strike, stddev = -.02, .001
    forwards = strike + np.array([-30., -8.3, -8., 0., 8., 8.3, 30.]) * stddev
    call = bachelier_unit_value(forwards, strike, stddev, True)
    put = bachelier_unit_value(forwards, strike, stddev, False)
    assert np.all(call > 0) and np.all(put > 0)
    np.testing.assert_allclose(call - put, forwards - strike, rtol=0, atol=5e-18)
    assert call[3] == pytest.approx(stddev / sqrt(2 * pi), rel=1e-15)


@pytest.mark.parametrize("call", [True, False])
def test_exact_zero_and_small_positive_vol_are_distinct(call):
    forwards = np.array([-.03, -.02, -.01])
    strike = -.02
    signed = forwards - strike if call else strike - forwards
    np.testing.assert_array_equal(
        bachelier_unit_value(forwards, strike, 0., call), np.maximum(signed, 0.))
    assert bachelier_unit_value(strike, strike, 0., call) == 0.
    for sigma in (1e-20, 1e-14):
        assert bachelier_price(strike, strike, sigma, 1., 1., payer=call) == pytest.approx(
            sigma / sqrt(2 * pi), rel=1e-15, abs=0.)


def test_scale_combination_avoids_premature_density_underflow():
    # This abstract rate-unit stress is intentionally not a market claim.
    # Density underflows by itself while a large sigma leaves a representable
    # OTM premium; the log-domain expression preserves it.
    sigma, x = 1e100, 40.
    strike, forward = 0., -x * sigma
    expected = _positive_integral(abs(forward / sigma), sigma)
    assert expected > 0
    assert bachelier_unit_value(forward, strike, sigma, True) == pytest.approx(
        expected, rel=2e-12, abs=0.)
    v = bachelier_unit_value(np.array([forward, 0.]), strike, sigma, True)
    assert v[0] == pytest.approx(expected, rel=2e-12, abs=0.)


def test_deep_tail_numerical_underflow_and_invalid_inputs():
    assert bachelier_unit_value(-1., 0., 1e-300, True) == 0.
    np.testing.assert_array_equal(
        bachelier_unit_value(np.array([-1., 1.]), 0., 1e-300, True), [0., 1.])
    for bad in (np.nan, np.inf):
        with pytest.raises(ValueError, match="finite"):
            bachelier_unit_value(bad, 0., 1., True)
    with pytest.raises(ValueError, match="nonnegative"):
        bachelier_unit_value(0., 0., -1., True)
