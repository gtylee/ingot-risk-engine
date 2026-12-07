from datetime import date
from math import exp

import QuantLib as ql
import pytest

from ingot.credit.term_structures import (
    build_hazard_rate_curve,
    build_loglinear_benchmark_curve,
)


def _qdate(day: date) -> ql.Date:
    return ql.Date(day.day, day.month, day.year)


def test_explicit_hazard_curve_uses_source_nodes_and_flat_extrapolation():
    asof = date(2026, 1, 5)
    end = date(2027, 1, 5)
    curve = build_hazard_rate_curve(
        asof, (asof, end), (.01, .01), ql.Actual365Fixed(), extrapolate=True)
    query = date(2026, 7, 5)
    assert curve.referenceDate() == _qdate(asof)
    assert curve.survivalProbability(_qdate(end), True) == pytest.approx(exp(-.01 * 365 / 365))
    assert 0 < curve.survivalProbability(_qdate(query), True) < 1


def test_loglinear_benchmark_curve_uses_discount_ratio_and_configured_clock():
    asof = date(2026, 1, 5)
    first = date(2027, 1, 5)
    second = date(2028, 1, 5)
    source = ql.FlatForward(_qdate(asof), .03, ql.Actual365Fixed())
    benchmark = ql.FlatForward(_qdate(asof), .02, ql.Actual365Fixed())
    curve = build_loglinear_benchmark_curve(
        asof, (first, second), source, benchmark, .4, ql.Actual365Fixed(), extrapolate=True)
    expected = (source.discount(_qdate(first)) / benchmark.discount(_qdate(first))) ** (1 / .6)
    midpoint = date(2026, 7, 6)
    values = curve.survival((asof, midpoint, first, date(2029, 1, 5)))
    assert values[0] == 1.0
    assert values[2] == pytest.approx(expected)
    assert values[0] > values[1] > values[2] > values[3] > 0


def test_loglinear_curve_rejects_out_of_horizon_without_extrapolation():
    asof = date(2026, 1, 5)
    first = date(2027, 1, 5)
    source = ql.FlatForward(_qdate(asof), .03, ql.Actual365Fixed())
    benchmark = ql.FlatForward(_qdate(asof), .02, ql.Actual365Fixed())
    curve = build_loglinear_benchmark_curve(
        asof, (first,), source, benchmark, 0.0, ql.Actual365Fixed(), extrapolate=False)
    with pytest.raises(ValueError, match="exceeds configured final pillar"):
        curve.survival((date(2028, 1, 5),))
