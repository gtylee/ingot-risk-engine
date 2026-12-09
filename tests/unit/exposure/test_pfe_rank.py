"""ORE-compatible PFE rank tests for optional numerical backends."""
import numpy as np
import pytest

from ingot.exposure import native_pfe_order_statistic, native_pfe_rank


def test_rank_uses_half_up_not_torch_nearest_half_even():
    # With 31 paths and q=.95, q*(n-1) is exactly 28.5. ORE selects index 29.
    assert native_pfe_rank(31, .95) == 29
    assert native_pfe_order_statistic(np.arange(31, dtype=float), .95) == 29.0


def test_rank_endpoints_and_half_rank_are_zero_based():
    assert native_pfe_rank(2, 0.0) == 0
    assert native_pfe_rank(2, 0.5) == 1
    assert native_pfe_rank(2, 1.0) == 1
    np.testing.assert_array_equal(
        native_pfe_order_statistic(np.array([100.0, 0.0]), .5), 100.0)


def test_order_statistic_is_value_ordered_and_clamps_negative_values():
    values = np.array([[5.0, -9.0], [5.0, -7.0], [1.0, -8.0], [3.0, -6.0]])
    # q=.25 selects the second smallest value in each date; negatives floor at zero.
    np.testing.assert_array_equal(native_pfe_order_statistic(values, .25), [3.0, 0.0])
    shuffled = values[[3, 1, 0, 2]]
    np.testing.assert_array_equal(native_pfe_order_statistic(shuffled, .25), [3.0, 0.0])


@pytest.mark.parametrize("bad", [-0.1, -1, 1.5, float("nan")])
def test_rank_rejects_invalid_quantiles(bad):
    with pytest.raises(ValueError):
        native_pfe_rank(3, bad)


def test_torch_order_statistic_matches_numpy_when_available():
    torch = pytest.importorskip("torch")
    values = torch.tensor([[5.0, -9.0], [5.0, -7.0], [1.0, -8.0], [3.0, -6.0]])
    actual = native_pfe_order_statistic(values, .25)
    np.testing.assert_array_equal(actual.numpy(), [3.0, 0.0])
    assert native_pfe_rank(31, .95) == 29


def test_pfe_is_positive_zero_and_output_only():
    values = np.array([-0.0, -0.0])
    result = native_pfe_order_statistic(values, .95)
    assert result == 0.0 and not np.signbit(result)
    torch = pytest.importorskip("torch")
    actual = native_pfe_order_statistic(torch.tensor(values, requires_grad=True), .95)
    assert not actual.requires_grad and not bool(torch.signbit(actual))
    half_rank = native_pfe_order_statistic(torch.arange(31, dtype=torch.float64), .95)
    assert half_rank.item() == 29.0
