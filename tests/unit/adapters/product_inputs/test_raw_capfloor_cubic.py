from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import QuantLib as ql
import pytest

from ingot.adapters.market_inputs.exposure_usd import ExposureUsdSources, build_exposure_usd_closure
from ingot.adapters.product_inputs.raw_capfloor import read_raw_usd_capfloor_case
from ingot.adapters.product_inputs.raw_capfloor_cubic import build_raw_usd_cubic_optionlets


EXPOSURE = Path('/private/tmp/pythonore-native-coverage-20261204-final/exposure_capfloor_xva/native/Examples')
RAW = Path('/private/tmp/pythonore-e2dff507c/Examples/Input')


@pytest.fixture(scope='module')
def cubic():
    ore = EXPOSURE/'Exposure/Input/ore_capfloor.xml'
    if not ore.exists() or not RAW.exists():
        pytest.skip('pinned original Exposure snapshot unavailable')
    case = read_raw_usd_capfloor_case(ore)
    curves = build_exposure_usd_closure(ExposureUsdSources(
        RAW/'curveconfig.xml', RAW/'conventions.xml', RAW/'market_20160205.txt'))
    return case, curves, build_raw_usd_cubic_optionlets(
        case, curves, EXPOSURE/'Input/conventions.xml')


def _hermite_kruger(xs, ys, query):
    """Independent Fritsch/Butland harmonic slopes and Hermite polynomial."""
    secant = [(b-a)/(v-u) for u, v, a, b in zip(xs, xs[1:], ys, ys[1:])]
    slopes = [0.0]*len(xs)
    for i in range(1, len(xs)-1):
        left, right = secant[i-1], secant[i]
        slopes[i] = 0.0 if left*right <= 0 else 2*left*right/(left+right)
    slopes[0] = (3*secant[0]-slopes[1])/2
    slopes[-1] = (3*secant[-1]-slopes[-2])/2
    i = min(max(next((n for n in range(len(xs)-1) if xs[n+1] >= query), len(xs)-2), 0), len(xs)-2)
    h = xs[i+1]-xs[i]
    z = (query-xs[i])/h
    return ((2*z**3-3*z*z+1)*ys[i] + (z**3-2*z*z+z)*h*slopes[i]
            + (-2*z**3+3*z*z)*ys[i+1] + (z**3-z*z)*h*slopes[i+1])


def test_all_228_term_helpers_and_tiny_positive_optionlet(cubic):
    _, _, result = cubic
    assert len(result.residuals) == 228
    assert len({r.quote_id for r in result.residuals}) == 228
    assert result.max_abs_unit_pv_residual < 1e-10
    assert len(result.fixing_dates) == 79
    assert len(result.pillar_dates) == 79
    assert result.volatilities[0][-1] > 0
    assert result.volatilities[0][-1] == pytest.approx(.01759074707928477, abs=1e-12)
    assert result.source == 'pinned_raw_QuantExt_Cubic_Cubic_mathematical_diagnostic'


def test_offgrid_two_axis_cubic_against_independent_hermite(cubic):
    _, _, result = cubic
    midpoint = result.fixing_dates[23] + (result.fixing_dates[24]-result.fixing_dates[23])/2
    strike = .0275
    t = (midpoint-result.asof).days/365
    across_strike = [_hermite_kruger(result.strikes, row, strike)
                     for row in result.volatilities]
    expected = _hermite_kruger(result.fixing_times, across_strike, t)
    assert result.volatility(midpoint, strike) == pytest.approx(expected, abs=1e-12)
    # Both axes recover all sampled knots, including the first and final edge.
    assert result.volatility(result.fixing_dates[0], result.strikes[0]) == pytest.approx(
        result.volatilities[0][0], abs=1e-15)
    assert result.volatility(result.fixing_dates[-1], result.strikes[-1]) == pytest.approx(
        result.volatilities[-1][-1], abs=1e-15)


def test_grid_extrapolation_is_explicit_and_source_roles_fail_closed(cubic):
    case, curves, result = cubic
    outside = result.fixing_dates[0] - timedelta(days=1)
    with pytest.raises(ValueError, match='outside calibrated'):
        result.volatility(outside, .03)
    with pytest.raises(ValueError, match='outside calibrated'):
        result.volatility(result.fixing_dates[10], .2)
    early = result.volatility(outside, .03, extrapolate=True)
    assert early == pytest.approx(.007467082486348548, abs=1e-15)
    across_strike = [_hermite_kruger(result.strikes, row, .03)
                     for row in result.volatilities]
    assert early == pytest.approx(_hermite_kruger(result.fixing_times, across_strike,
        (outside-result.asof).days/365), abs=1e-15)
    with pytest.raises(ValueError, match='USD curve nodes differ from their frozen source-built economics'):
        build_raw_usd_cubic_optionlets(case,
            replace(curves, usd1d=curves.usd3m, usd3m=curves.usd1d),
            EXPOSURE/'Input/conventions.xml')
    with pytest.raises(ValueError, match='dates must match'):
        build_raw_usd_cubic_optionlets(replace(case, asof=date(2016, 2, 8)),
                                       curves, EXPOSURE/'Input/conventions.xml')
    with pytest.raises(ValueError, match='unsupported USD cap/floor volatility configuration'):
        build_raw_usd_cubic_optionlets(replace(case, interpolation_method='Bilinear'),
                                       curves, EXPOSURE/'Input/conventions.xml')
    # Identical dated DFs do not imply the same off-pillar discount factors.
    log_cubic = ql.LogCubicDiscountCurve(list(curves.usd1d.dates()),
        list(curves.usd1d.discounts()), ql.Actual365Fixed())
    log_cubic.enableExtrapolation()
    assert list(log_cubic.discounts()) == list(curves.usd1d.discounts())
    between = curves.usd1d.dates()[5] + 30
    assert abs(log_cubic.discount(between) - curves.usd1d.discount(between)) > 1e-10
    with pytest.raises(ValueError, match='USD curve nodes differ from their frozen source-built economics'):
        build_raw_usd_cubic_optionlets(case, replace(curves, usd1d=log_cubic),
                                       EXPOSURE/'Input/conventions.xml')
