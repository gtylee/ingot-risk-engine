import math

import pytest

from ingot.market_builders.root_finding import solve_bisection


def _fixed_iterations(function, lower, upper, iterations):
    low_value, high_value = function(lower), function(upper)
    low, high = lower, upper
    for _ in range(iterations):
        middle = (low + high) / 2.0
        middle_value = function(middle)
        if middle_value * low_value <= 0.0:
            high, high_value = middle, middle_value
        else:
            low, low_value = middle, middle_value
    root = (low + high) / 2.0
    return root, function(root)


def test_bisection_stops_when_float_midpoint_stalls_without_changing_result():
    actual_calls = 0

    def objective(value):
        nonlocal actual_calls
        actual_calls += 1
        return value * value - 2.0

    expected = _fixed_iterations(lambda value: value * value - 2.0, 0.0, 2.0, 120)
    actual = solve_bisection(objective, 0.0, 2.0, iterations=120)

    assert actual == expected
    assert abs(actual[1]) < 1e-14
    assert actual_calls < 60


def test_bisection_preserves_endpoint_bracket_behavior_and_unbracketed_rejection():
    objective = lambda value: value
    assert solve_bisection(objective, 0.0, 1.0, iterations=120) == _fixed_iterations(
        objective, 0.0, 1.0, 120)
    with pytest.raises(ValueError, match="not bracketed"):
        solve_bisection(lambda value: value * value + 1.0, -1.0, 1.0, iterations=120)


@pytest.mark.parametrize(
    ("lower", "upper", "midpoint_sign"),
    [(-math.ulp(0.0), 0.0, -1.0), (-0.0, math.ulp(0.0), 1.0)],
)
def test_bisection_keeps_sign_sensitive_zero_midpoint_iterations(
    lower, upper, midpoint_sign
):
    evaluated_zero_signs = []

    def objective(value):
        if value == 0.0:
            evaluated_zero_signs.append(math.copysign(1.0, value))
        return math.copysign(1.0, value)

    expected = _fixed_iterations(lambda value: math.copysign(1.0, value), lower, upper, 8)
    actual = solve_bisection(objective, lower, upper, iterations=8)

    assert actual == expected
    assert math.copysign(1.0, actual[0]) == math.copysign(1.0, expected[0]) == 1.0
    assert math.copysign(1.0, actual[1]) == math.copysign(1.0, expected[1]) == 1.0
    assert midpoint_sign in evaluated_zero_signs
