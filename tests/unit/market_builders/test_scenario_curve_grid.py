from datetime import date
from hashlib import sha256

import QuantLib as ql
import numpy as np
import pytest

from ingot.adapters.scenario_inputs.ore_exposure_sim_market_grid import (
    resolve_ore_exposure_sim_market_grid,
)
from ingot.errors import UnsupportedInputError


def _xml(tenors="3M,6M,1Y,2Y", interpolation="LogLinear", extrapolation="Y"):
    return (
        "<Simulation><Market><YieldCurves><Configuration>"
        f"<Tenors>{tenors}</Tenors><Interpolation>{interpolation}</Interpolation>"
        f"<Extrapolation>{extrapolation}</Extrapolation>"
        "</Configuration></YieldCurves></Market></Simulation>"
    ).encode()


def test_ore_simulation_curve_grid_samples_and_reconstructs_loglinear_discounts():
    source = _xml()
    grid = resolve_ore_exposure_sim_market_grid(
        source, expected_sha256=sha256(source).hexdigest())
    asof = ql.Date(5, 2, 2016)
    curve = ql.FlatForward(asof, 0.027, ql.Actual365Fixed(), ql.Continuous)
    curve.enableExtrapolation()
    sampled = grid.sample(curve, date(2016, 2, 5))
    assert grid.tenors == ("3M", "6M", "1Y", "2Y")
    assert sampled.allowsExtrapolation()
    tenors = tuple(ql.Period(token) for token in grid.tenors)
    node_dates = tuple(asof + tenor for tenor in tenors)
    for node in node_dates:
        assert sampled.discount(node) == pytest.approx(curve.discount(node), abs=1e-14)
    midpoint = asof + ql.Period(9, ql.Months)
    left, right = node_dates[1], node_dates[2]
    weight = (sampled.dayCounter().yearFraction(left, midpoint)
              / sampled.dayCounter().yearFraction(left, right))
    expected = sampled.discount(left) ** (1.0 - weight) * sampled.discount(right) ** weight
    assert sampled.discount(midpoint) == pytest.approx(expected, abs=1e-13)


def test_ore_simulation_curve_grid_rejects_changed_source_and_unsupported_recipe():
    source = _xml()
    digest = sha256(source).hexdigest()
    with pytest.raises(UnsupportedInputError, match="source changed"):
        resolve_ore_exposure_sim_market_grid(source, expected_sha256="0" * 64)
    unsupported = _xml(interpolation="LinearZero")
    with pytest.raises(UnsupportedInputError, match="unsupported ScenarioSimMarket curve grid"):
        resolve_ore_exposure_sim_market_grid(
            unsupported, expected_sha256=sha256(unsupported).hexdigest())


def test_ore_legacy_boolean_extrapolation_uses_pinned_flat_forward_default():
    source = _xml(extrapolation="N")
    grid = resolve_ore_exposure_sim_market_grid(
        source, expected_sha256=sha256(source).hexdigest())
    assert grid.extrapolation == "FlatFwd"


def test_moving_curve_interpolation_uses_curve_clock_and_flat_forward_tail():
    source = _xml(tenors="3M,6M,1Y")
    grid = resolve_ore_exposure_sim_market_grid(
        source, expected_sha256=sha256(source).hexdigest())
    valuation = date(2016, 2, 5)
    nodes = grid.node_dates(valuation)
    assert nodes == (valuation, date(2016, 5, 5), date(2016, 8, 5), date(2017, 2, 5))
    matrix = np.array([[1.0, 0.99, 0.975, 0.94],
                       [1.0, 0.98, 0.96, 0.91]])
    dc = ql.Actual365Fixed()
    qnodes = tuple(ql.Date(day.day, day.month, day.year) for day in nodes)
    target = ql.Date(5, ql.November, 2016)
    actual = grid.interpolate_moving_discounts(
        valuation, date(target.year(), target.month(), target.dayOfMonth()),
        matrix, dc, asof=valuation, allow_extrapolation=True)
    left = dc.yearFraction(qnodes[2], target) / dc.yearFraction(qnodes[2], qnodes[3])
    expected = np.exp(np.log(matrix[:, 2])
                      + left * (np.log(matrix[:, 3]) - np.log(matrix[:, 2])))
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-14)

    beyond = qnodes[-1] + ql.Period("6M")
    with pytest.raises(ValueError, match="beyond its configured tenor horizon"):
        grid.interpolate_moving_discounts(
            valuation, date(beyond.year(), beyond.month(), beyond.dayOfMonth()),
            matrix, dc, asof=valuation, allow_extrapolation=False)

    # ORE's SSM moves its reference date and node quotes while retaining the
    # numeric tenor coordinates established at asof. A different month length
    # must not move the interpolation knots themselves.
    moved = date(2016, 3, 7)
    maturity = date(2016, 6, 7)
    q_moved = ql.Date.from_date(moved)
    q_maturity = ql.Date.from_date(maturity)
    target_time = dc.yearFraction(q_moved, q_maturity)
    times = [dc.yearFraction(qnodes[0], value) for value in qnodes]
    weight = (target_time - times[1]) / (times[2] - times[1])
    expected = np.exp(np.log(matrix[:, 1])
                      + weight * (np.log(matrix[:, 2]) - np.log(matrix[:, 1])))
    np.testing.assert_allclose(grid.interpolate_moving_discounts(
        moved, maturity, matrix, dc, asof=valuation, allow_extrapolation=True),
        expected, rtol=0, atol=1e-14)


def test_moving_nodes_apply_the_pinned_ore_discount_floor_before_reconstruction():
    source = _xml()
    grid = resolve_ore_exposure_sim_market_grid(
        source, expected_sha256=sha256(source).hexdigest())
    floored = grid.apply_moving_discount_floor(
        np.array([[1.0, 1e-8, 0.4], [1.0, 0.0, 0.2]]))
    np.testing.assert_array_equal(floored, np.array([[1.0, 1e-5, 0.4],
                                                     [1.0, 1e-5, 0.2]]))
    assert not floored.flags.writeable
    with pytest.raises(ValueError, match="finite non-negative"):
        grid.apply_moving_discount_floor(np.array([[1.0, -1e-8]]))


@pytest.mark.parametrize("day_counter", [ql.Actual360(), ql.Actual365Fixed(), ql.ActualActual(ql.ActualActual.ISDA)])
def test_prepared_moving_geometry_matches_scalar_formula_and_owns_log_nodes(day_counter):
    source = _xml(tenors="3M,6M,1Y")
    grid = resolve_ore_exposure_sim_market_grid(source, expected_sha256=sha256(source).hexdigest())
    asof = date(2016, 2, 29)
    dates = tuple(ql.Date.from_date(day) for day in grid.node_dates(asof))
    times = np.array([float(day_counter.yearFraction(dates[0], day)) for day in dates])
    matrix = np.array([[1.0, 0.995, 0.98, 0.94], [1.0, 1.01, 0.95, 1e-5]])
    geometry = grid.moving_geometry(asof, day_counter)
    prepared = geometry.prepare(matrix)
    assert not geometry.times.flags.writeable and not prepared.log_discounts.flags.writeable
    expected_nodes = matrix.copy()
    matrix[:, 1:] = 0.123  # prepared logs must not alias caller's node quotes
    for val, maturity in ((date(2016, 3, 31), date(2016, 7, 1)),
                          (date(2017, 2, 28), date(2018, 12, 31)),
                          (asof, asof)):
        t = float(day_counter.yearFraction(ql.Date.from_date(val), ql.Date.from_date(maturity)))
        right = min(len(times)-1, int(np.searchsorted(times,t,side="right")))
        left = right-1
        weight = (t-times[left])/(times[right]-times[left])
        logs = np.log(expected_nodes)
        want = np.exp(logs[:, left]+weight*(logs[:,right]-logs[:,left]))
        got = prepared.discount(val, maturity, allow_extrapolation=True)
        np.testing.assert_array_equal(got, want)
        assert not got.flags.writeable
    with pytest.raises(ValueError, match="beyond its configured tenor horizon"):
        prepared.discount(asof, date(2021,1,1), allow_extrapolation=False)
    with pytest.raises(ValueError, match="must not precede"):
        prepared.discount(asof, date(2015,1,1), allow_extrapolation=True)
    with pytest.raises(ValueError, match="positive path-by-tenor"):
        geometry.prepare(np.array([[1., 0.2, 0., 0.4]]))


def test_moving_geometry_shares_only_date_weights_and_respects_live_policy():
    from ingot.market_builders.scenario_curve_grid import MovingDiscountGeometry

    asof, horizon = date(2016, 2, 29), date(2018, 3, 1)
    curve = ql.FlatForward(ql.Date.from_date(asof), 0.02, ql.Actual360())
    geometry = MovingDiscountGeometry(asof, curve.dayCounter(), np.array([0., 1.]))
    for node in (0.96, 0.98):
        prepared = geometry.prepare(np.array([[1., node]]))
        result = prepared.discount(asof, horizon, allow_extrapolation=True)
        t = (horizon - asof).days / 360.
        np.testing.assert_array_equal(result, np.exp(t * np.log([node])))
        assert len(geometry._weights) == 1
        with pytest.raises(ValueError, match="beyond"):
            prepared.discount(asof, horizon, allow_extrapolation=False)
    with pytest.raises(ValueError):
        geometry.times.setflags(write=True)
    other = ql.FlatForward(ql.Date.from_date(asof), 0.02, ql.Business252())
    assert MovingDiscountGeometry(asof, other.dayCounter(), geometry.times)._weights is None


@pytest.mark.parametrize("counter,fixed", [
    (ql.Actual365Fixed(), True), (ql.Actual360(), True),
    (ql.ActualActual(ql.ActualActual.ISDA), False)])
def test_moving_weight_reuse_only_for_fixed_denominator_elapsed_days(counter, fixed):
    source = _xml()
    grid = resolve_ore_exposure_sim_market_grid(
        source, expected_sha256=sha256(source).hexdigest())
    curve = ql.FlatForward(ql.Date(1, 1, 2019), .02, counter)
    geometry = grid.moving_geometry(date(2019, 1, 1), curve.dayCounter())
    pairs = [(date(year, 1, 1), date(year, 2, 1)) for year in (2019, 2020)]
    for start, end in pairs:
        fresh = grid.moving_geometry(date(2019, 1, 1), curve.dayCounter())
        assert geometry._bracket(start, end, True) == fresh._bracket(start, end, True)
    assert len(geometry._weights) == (1 if fixed else 2)
    far = date(2024, 1, 1)
    geometry._bracket(pairs[0][0], far, True)
    with pytest.raises(ValueError, match="tenor horizon"):
        geometry._bracket(pairs[0][0], far, False)
