"""Native DiscountRatioModifiedCurve combines the numeric-time discounts."""
import math

import QuantLib as ql
import pytest

from ingot.market_builders.curve_nodes import (
    DiscountCurveNodes, build_discount_ratio_curve,
    freeze_aligned_loglinear_discount_ratio,
)


def _curve(anchor, days, values, dc, calendar=ql.NullCalendar()):
    curve = ql.DiscountCurve([anchor + d for d in days], values, dc, calendar)
    curve.enableExtrapolation()
    return curve


def _mixed_curves():
    asof = ql.Date(2, 1, 2024)
    # Distinct dates are valid: the native ratio's reference is the base's.
    # The other two curves are queried at the same *numeric* elapsed time.
    return (
        _curve(asof, (0, 365, 880, 1642), (1., .975, .924, .842),
               ql.Actual365Fixed(), ql.TARGET()),
        _curve(asof + 3, (0, 364, 708, 1497), (1., .960, .930, .809),
               ql.Actual360()),
        _curve(asof - 2, (0, 477, 930, 1822), (1., .965, .920, .784),
               ql.Actual365Fixed()),
    )


def _native_formula(curves, t):
    base, numerator, denominator = curves
    return base.discount(t) * numerator.discount(t) / denominator.discount(t)


def test_ratio_preserves_numeric_clock_and_intraday_knot_geometry():
    curves = _mixed_curves()
    base, numerator, denominator = curves
    result = build_discount_ratio_curve(*curves)
    assert result.referenceDate() == base.referenceDate()
    assert result.dayCounter().name() == base.dayCounter().name()
    assert result.calendar().name() == base.calendar().name()
    assert result.allowsExtrapolation()
    # The numerator's 364/360 knot maps to a fractional number of base
    # 365-clock days. An integer dated-node union cannot preserve this kink.
    knot = numerator.times()[1]
    assert not math.isclose(knot * 365, round(knot * 365), abs_tol=1e-12)
    grid = {0., .031, 6.234567}
    for curve in curves:
        for t in curve.times():
            grid.add(t)
            if t > 0:
                grid.update((t - 1e-8, t + 1e-8))
    grid.update(i / 365 for i in range(0, 3001, 7))
    handle = ql.YieldTermStructureHandle(result)
    for t in sorted(grid):
        expected = _native_formula(curves, t)
        assert result.discount(t) == pytest.approx(expected, rel=2e-14, abs=1e-15)
        assert handle.discount(t) == pytest.approx(expected, rel=2e-14, abs=1e-15)
    for days in range(0, 3001, 7):
        day = base.referenceDate() + days
        assert result.discount(day) == pytest.approx(
            _native_formula(curves, base.timeFromReference(day)), rel=2e-14, abs=1e-15)
    different_clock_day = base.referenceDate() + 600
    calendar_product = (base.discount(different_clock_day)
                        * numerator.discount(different_clock_day)
                        / denominator.discount(different_clock_day))
    assert abs(result.discount(different_clock_day) - calendar_product) > 1e-4
    owned = tuple(DiscountCurveNodes.from_quantlib(c.dates(), c.discounts()).to_quantlib(
        c.dayCounter()) for c in curves)
    with pytest.raises(ValueError, match="aligned source clocks"):
        freeze_aligned_loglinear_discount_ratio(*owned)


def test_flat_ratio_regression_inherits_base_clock_not_numerator_clock():
    asof = ql.Date(2, 1, 2024)
    # Source-native independent flat-continuous identity.
    curves = tuple(ql.FlatForward(asof, rate, dc) for rate, dc in (
        (.03, ql.Actual365Fixed()), (.05, ql.Actual360()),
        (.04, ql.Actual365Fixed())))
    for curve in curves:
        curve.enableExtrapolation()
    result = build_discount_ratio_curve(*curves)
    end = ql.Date(2, 1, 2029)
    assert result.discount(end) == pytest.approx(
        math.exp(-.04 * curves[0].timeFromReference(end)), abs=1e-15)
    assert result.discount(end) == pytest.approx(.8185513249057705, abs=1e-15)


def test_aligned_frozen_transport_preserves_original_loglinear_nodes_and_tails():
    base = _mixed_curves()[0]
    asof = base.referenceDate()
    curves = (
        base,
        _curve(asof, (0, 200, 850, 1649), (1., .985, .926, .8), base.dayCounter()),
        _curve(asof, (0, 280, 822, 1509), (1., .967, .912, .81), base.dayCounter()),
    )
    curves = tuple(DiscountCurveNodes.from_quantlib(c.dates(), c.discounts()).to_quantlib(
        c.dayCounter()) for c in curves)
    frozen = freeze_aligned_loglinear_discount_ratio(*curves)
    expected_dates = sorted(set(d for c in curves for d in c.dates()))
    assert frozen.dates() == tuple(expected_dates)
    assert frozen.discounts() == tuple(
        _native_formula(curves, base.timeFromReference(d)) for d in expected_dates)
    live = build_discount_ratio_curve(*curves)
    for days in range(0, 3001, 7):
        t = base.timeFromReference(asof + days)
        expected = _native_formula(curves, t)
        assert frozen.discount(t) == pytest.approx(expected, rel=0.0, abs=1e-12)
        assert live.discount(t) == pytest.approx(expected, rel=2e-14, abs=1e-15)


def test_composition_never_forces_extrapolation_on_non_extrapolating_source():
    curves = _mixed_curves()
    for i in range(len(curves)):
        curves[i].disableExtrapolation()
        with pytest.raises(ValueError, match="extrapolating source"):
            build_discount_ratio_curve(*curves)
        with pytest.raises(ValueError, match="extrapolating source"):
            freeze_aligned_loglinear_discount_ratio(*curves)
        curves[i].enableExtrapolation()


def test_nonlinear_curve_keeps_live_interpolation_not_dated_loglinear_approximation():
    base, _, denominator = _mixed_curves()
    anchor = base.referenceDate()
    numerator = ql.ZeroCurve(
        [anchor, anchor + 365, anchor + 722, anchor + 1289],
        [.01, .05, -.01, .04], ql.Actual365Fixed())
    numerator.enableExtrapolation()
    curves = (base, numerator, denominator)
    ratio = build_discount_ratio_curve(*curves)
    for i in range(1, 3000, 17):
        t = i / 365
        assert ratio.discount(t) == pytest.approx(
            _native_formula(curves, t), rel=2e-14, abs=1e-15)
    with pytest.raises(ValueError, match="log-linear discount"):
        freeze_aligned_loglinear_discount_ratio(*curves)


def test_live_ratio_handle_rejects_later_source_range_policy_change():
    curves = _mixed_curves()
    ratio = build_discount_ratio_curve(*curves)
    handle = ql.YieldTermStructureHandle(ratio)
    assert math.isfinite(handle.discount(10.))
    curves[1].disableExtrapolation()
    with pytest.raises(RuntimeError):
        handle.discount(10.)


def test_frozen_transport_rejects_unowned_curve_with_jumps():
    anchor = ql.Date(2, 1, 2024)
    dc = ql.Actual365Fixed()
    dates = [anchor, anchor+365, anchor+730]
    curves = tuple(DiscountCurveNodes.from_quantlib(dates, dfs).to_quantlib(dc)
                   for dfs in ([1., .97, .93], [1., .96, .90]))
    denominator = ql.DiscountCurve(dates, [1., .98, .94], dc, ql.NullCalendar(),
                                  [ql.QuoteHandle(ql.SimpleQuote(.98))],
                                  [anchor+200])
    denominator.enableExtrapolation()
    with pytest.raises(ValueError, match="owned jump-free"):
        freeze_aligned_loglinear_discount_ratio(curves[0], curves[1], denominator)
    live = build_discount_ratio_curve(curves[0], curves[1], denominator)
    for day in (anchor+199, anchor+200, anchor+201):
        t = curves[0].timeFromReference(day)
        assert live.discount(day) == pytest.approx(
            _native_formula((*curves, denominator), t), rel=2e-14)
