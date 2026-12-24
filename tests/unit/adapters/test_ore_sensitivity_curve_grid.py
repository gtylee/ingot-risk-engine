from math import exp, log
from datetime import date

import pytest

import QuantLib as ql

from ingot.adapters.risk_inputs.ore_sensitivity_curve import (
    OREDiscountGridValue, sensitivity_linear_zero_curve_grid,
)


def test_linear_zero_grid_matches_ore_zero_rate_interpolation_and_flat_forward_tail():
    times = (0.0, 1.0, 2.0, 4.0)
    discounts = (1.0, exp(-0.02), exp(-0.05), exp(-0.12))
    grid = OREDiscountGridValue(times, discounts, "LinearZero", "FlatFwd")

    # ORE derives continuously compounded zero rates from each sampled DF.
    zeros = (0.02, 0.05 / 2.0, 0.12 / 4.0)
    assert grid.discount(0.0) == 1.0
    assert grid.discount(1.0) == pytest.approx(discounts[1], abs=1e-15)
    assert grid.discount(1.5) == pytest.approx(exp(-0.03375), abs=1e-15)
    assert grid.discount(3.0) == pytest.approx(exp(-0.0825), abs=1e-15)

    # Pinned QuantExt uses the last linear-zero segment's instantaneous
    # forward for FlatFwd extrapolation.
    last_zero = zeros[-1]
    last_slope = (zeros[-1] - zeros[-2]) / (4.0 - 2.0)
    last_forward = last_zero + 4.0 * last_slope
    assert grid.discount(5.0) == pytest.approx(discounts[-1] * exp(-last_forward), abs=1e-15)
    epsilon = 1e-6
    before = grid.discount(4.0 - epsilon)
    after = grid.discount(4.0 + epsilon)
    assert before == pytest.approx(discounts[-1] * exp(last_forward * epsilon), abs=2e-14)
    assert after == pytest.approx(discounts[-1] * exp(-last_forward * epsilon), abs=2e-14)
    forward_left = -log(discounts[-1] / before) / epsilon
    forward_right = -log(after / discounts[-1]) / epsilon
    assert forward_left == pytest.approx(last_forward, abs=1e-8)
    assert forward_right == pytest.approx(last_forward, abs=1e-8)


def test_loglinear_grid_and_flat_zero_tail_keep_the_existing_contract():
    discounts = (1.0, 0.98, 0.93)
    grid = OREDiscountGridValue((0.0, 1.0, 3.0), discounts, "LogLinear", "FlatZero")
    expected = exp(log(0.98) + 0.5 * (log(0.93) - log(0.98)))
    assert grid.discount(2.0) == pytest.approx(expected, abs=1e-15)
    assert grid.discount(6.0) == pytest.approx(0.93 ** 2, abs=1e-15)


def test_linear_zero_candidate_rebuild_matches_inside_grid_and_keeps_tail_fail_closed():
    asof = date(2016, 2, 5)
    reference = ql.Date(5, ql.February, 2016)
    day_counter = ql.Actual365Fixed()
    dates = tuple(reference + ql.Period(token) for token in ("1Y", "2Y", "4Y"))
    times = tuple(day_counter.yearFraction(reference, day) for day in dates)
    discounts = tuple(exp(-rate * time) for rate, time in zip((0.02, 0.025, 0.03), times))
    grid = OREDiscountGridValue((0.0, *times), (1.0, *discounts), "LinearZero", "FlatFwd")
    curve = sensitivity_linear_zero_curve_grid(asof, dates, discounts, day_counter)
    for time in (0.0, times[0], (times[0] + times[1]) / 2.0, times[1],
                 (times[1] + times[2]) / 2.0, times[2]):
        assert curve.discount(time) == pytest.approx(grid.discount(time), abs=2e-14)
    with pytest.raises(RuntimeError):
        curve.discount(times[-1] + 0.25)

    bumped = list(discounts)
    bumped[1] = exp(-(-log(discounts[1]) / times[1] + 0.0001) * times[1])
    bumped_curve = sensitivity_linear_zero_curve_grid(asof, dates, bumped, day_counter)
    assert bumped_curve.discount(times[0]) == pytest.approx(discounts[0], abs=1e-15)
    assert bumped_curve.discount(times[1]) == pytest.approx(bumped[1], abs=1e-15)
    assert bumped_curve.discount(times[2]) == pytest.approx(discounts[2], abs=1e-15)
    assert bumped_curve.discount((times[1] + times[2]) / 2.0) != pytest.approx(
        curve.discount((times[1] + times[2]) / 2.0), abs=1e-12)


@pytest.mark.parametrize(
    "times,discounts,interpolation,extrapolation",
    [
        ((0.0,), (1.0,), "LinearZero", "FlatFwd"),
        ((0.0, 1.0), (1.0, 0.0), "LinearZero", "FlatFwd"),
        ((0.0, 1.0), (1.0, 0.99), "Cubic", "FlatFwd"),
        ((0.0, 1.0), (1.0, 0.99), "LinearZero", "Cubic"),
        ((0.0, 1.0, 1.0), (1.0, 0.99, 0.98), "LinearZero", "FlatFwd"),
    ],
)
def test_grid_rejects_invalid_or_unproved_curve_recipes(times, discounts, interpolation, extrapolation):
    with pytest.raises(ValueError):
        OREDiscountGridValue(times, discounts, interpolation, extrapolation)
