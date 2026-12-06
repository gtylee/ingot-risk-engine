import numpy as np
import pytest

from ingot.simulation.domestic_gaussian_moments import gaussian_exponential_moment


def test_vector_gaussian_moment_matches_direct_quadratic_form():
    means = np.array([[.1, .3], [-.2, .5]])
    covariance = np.array([[.4, .1], [.1, .2]])
    coefficients = np.array([2.0, -1.0])
    expected = np.exp(means @ coefficients + .5 * coefficients @ covariance @ coefficients)
    np.testing.assert_allclose(
        gaussian_exponential_moment(means, covariance, coefficients), expected,
        rtol=1e-14, atol=0.0)


@pytest.mark.parametrize("covariance", [
    np.array([[1.0, .2], [.1, 1.0]]),
    np.array([[1.0, 2.0], [2.0, 1.0]]),
])
def test_invalid_gaussian_covariance_is_rejected(covariance):
    with pytest.raises(ValueError):
        gaussian_exponential_moment(np.zeros((3, 2)), covariance, np.ones(2))
