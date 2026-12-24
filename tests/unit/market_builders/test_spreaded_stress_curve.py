from math import exp, log

import pytest

from ingot.market_builders.spreaded_stress_curve import (
    SpreadedStressCurve,
    SpreadedStressCurveError,
    spreaded_stress_discount_factors,
    spreaded_stress_discounts_by_role,
)


_DIGEST = "a" * 64


def _state(*, shifts=(0.0, 0.0, 0.0), shift_type="Absolute", query_times=(1.0, 2.0, 3.0, 4.0),
           interpolation="LogLinear", extrapolation="FlatZero"):
    return SpreadedStressCurve(
        curve_id="Yield/EUR/EUR-ESTER",
        source_sha256=_DIGEST,
        grid_times=(1.0, 2.0, 4.0),
        base_discounts=tuple(exp(-0.02 * t) for t in (1.0, 2.0, 4.0)),
        shift_times=(1.0, 2.0, 4.0),
        shifts=shifts,
        shift_type=shift_type,
        query_times=query_times,
        query_base_discounts=tuple(exp(-0.02 * t) for t in query_times),
        interpolation=interpolation,
        extrapolation=extrapolation,
    )


def test_zero_stress_is_source_curve_identity():
    state = _state(shifts=(0.0, 0.0, 0.0), query_times=(0.0, 0.5, 1.0, 3.0, 4.0, 6.0))
    assert spreaded_stress_discount_factors(state) == pytest.approx(
        state.query_base_discounts, rel=2e-15, abs=2e-15)


def test_single_nonzero_knot_uses_ore_triangular_shift_and_loglinear_spread():
    state = _state(shifts=(0.0, 0.01, 0.0), query_times=(2.0, 3.0))
    actual = spreaded_stress_discount_factors(state)
    # At 2Y the selected bucket has full weight. At 3Y it has 1/2 weight
    # between its 2Y knot and the next 4Y knot.
    assert actual[0] == pytest.approx(exp(-0.03 * 2.0), rel=1e-14)
    # Spread ratios interpolate in log space: log(q) is -0.01 at 3Y,
    # while the supplied base curve contributes exp(-0.06).
    assert actual[1] == pytest.approx(exp(-0.06 - 0.01), rel=1e-14)


def _independent_ore_ratio_oracle(state: SpreadedStressCurve, query_time: float) -> float:
    """Reproduce ORE source equations independently of the module helpers."""
    base_zero = tuple(-log(df) / t for t, df in zip(state.grid_times, state.base_discounts))
    shifted = []
    for i, t in enumerate(state.grid_times):
        knot = state.shift_times[1]
        left, right = state.shift_times[0], state.shift_times[2]
        if t <= left or t >= right:
            weight = 0.0
        elif t <= knot:
            weight = (t - left) / (knot - left)
        else:
            weight = (right - t) / (right - knot)
        shifted_zero = base_zero[i] + weight * state.shifts[1]
        shifted.append(-(shifted_zero - base_zero[i]) * t)

    times = (0.0, *state.grid_times)
    logs = (0.0, *shifted)
    if query_time > times[-1]:
        log_ratio = logs[-1] * query_time / times[-1]
    else:
        right_index = next(i for i, t in enumerate(times) if t >= query_time)
        if times[right_index] == query_time:
            log_ratio = logs[right_index]
        else:
            left_index = right_index - 1
            fraction = (query_time - times[left_index]) / (times[right_index] - times[left_index])
            log_ratio = logs[left_index] + fraction * (logs[right_index] - logs[left_index])
    return exp(-0.02 * query_time + log_ratio)


def test_between_knot_and_flatzero_tail_match_independent_ore_oracle():
    state = _state(shifts=(0.0, 0.01, 0.0), query_times=(2.5, 3.0, 5.0))
    actual = spreaded_stress_discount_factors(state)
    expected = tuple(_independent_ore_ratio_oracle(state, t) for t in state.query_times)
    assert actual == pytest.approx(expected, rel=2e-15, abs=2e-15)


def test_index_and_discount_alias_share_one_source_stress_result():
    state = _state(shifts=(0.0, 0.01, 0.0), query_times=(2.0, 3.0))
    by_role = spreaded_stress_discounts_by_role({"discount": state, "index": state})
    assert by_role["discount"] == by_role["index"]
    assert by_role["discount"] == spreaded_stress_discount_factors(state)


def test_conflicting_stress_for_aliased_source_is_rejected():
    discount = _state(shifts=(0.0, 0.01, 0.0))
    index = _state(shifts=(0.0, 0.02, 0.0))
    with pytest.raises(SpreadedStressCurveError, match="conflicting source or stress"):
        spreaded_stress_discounts_by_role({"discount": discount, "index": index})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"interpolation": "LinearZero"},
        {"extrapolation": "None"},
        {"shift_type": "Parallel"},
    ],
)
def test_unverified_curve_modes_are_rejected(kwargs):
    with pytest.raises(SpreadedStressCurveError):
        _state(**kwargs)
