from datetime import date
import random

import QuantLib as ql
import pytest

from ingot.market_builders.curve_views import build_quantlib_curve_mapping


ASOF = date(2016, 2, 5)
DATES = (ASOF, date(2017, 2, 6), date(2019, 2, 5), date(2022, 2, 5), date(2026, 2, 5))


def _ql_dates():
    return tuple(ql.Date(day.day, day.month, day.year) for day in DATES)


def _interpolator(method):
    ci = ql.CubicInterpolation
    if method in ("NaturalCubic", "LogNaturalCubic"):
        return (ql.LogCubic if method.startswith("Log") else ql.Cubic)(ci.Kruger, True)
    if method in ("FinancialCubic", "LogFinancialCubic"):
        return (ql.LogCubic if method.startswith("Log") else ql.Cubic)(
            ci.Kruger, True, ci.SecondDerivative, 0.0, ci.FirstDerivative)
    if method == "Hermite":
        return ql.Cubic(ci.Parabolic)
    if method == "CubicSpline":
        return ql.Cubic(ci.Spline, False, ci.SecondDerivative, 0.0,
                        ci.SecondDerivative, 0.0)
    if method in ("LogCubicSpline", "MonotonicLogCubicSpline"):
        return ql.LogCubic(
            ci.Spline, method == "MonotonicLogCubicSpline", ci.SecondDerivative,
            0.0, ci.SecondDerivative, 0.0)
    raise AssertionError(method)


@pytest.mark.parametrize("method", [
    "LogNaturalCubic", "LogFinancialCubic", "LogCubicSpline",
    "MonotonicLogCubicSpline",
])
def test_log_cubic_discount_methods_reconstruct_native_quantlib_curve(method):
    qdates = _ql_dates()
    source = ql.LogCubicDiscountCurve(
        qdates, (1.0, 1.006, 0.99, 0.94, 0.90), ql.Actual365Fixed(),
        ql.TARGET(), _interpolator(method))
    horizon = date(2027, 2, 5)
    mapped = build_quantlib_curve_mapping(
        source, role="discount", through_date=horizon, source_identity=f"log-cubic:{method}",
        allow_extrapolation=True, jump_factors=(), interpolation_method=method)
    assert mapped.snapshot.interpolation_method == method
    assert mapped.view.discount_date(DATES[1]) > 1.0
    rng = random.Random(103)
    for _ in range(20):
        value_date = date.fromordinal(ASOF.toordinal() + rng.randrange((horizon - ASOF).days + 1))
        qdate = ql.Date(value_date.day, value_date.month, value_date.year)
        assert mapped.view.discount_date(value_date) == pytest.approx(
            source.discount(qdate, True), rel=1e-12, abs=1e-14)
    model_time = (date(2023, 4, 15) - ASOF).days / 365.0
    ql_forward = source.forwardRate(
        model_time - 1e-5, model_time + 1e-5, ql.Continuous, ql.Annual, True).rate()
    assert mapped.view.instantaneous_forward_time(model_time) == pytest.approx(
        ql_forward, abs=2e-7)


@pytest.mark.parametrize("method", ["NaturalCubic", "FinancialCubic", "Hermite", "CubicSpline"])
def test_cubic_zero_methods_keep_zero_rate_node_representation(method):
    qdates = _ql_dates()
    rates = (-0.01, 0.005, 0.018, 0.024, 0.021)
    source = ql.CubicZeroCurve(
        qdates, rates, ql.Actual365Fixed(), ql.TARGET(), _interpolator(method))
    mapped = build_quantlib_curve_mapping(
        source, role="projection", through_date=DATES[-1],
        source_identity=f"cubic-zero:{method}", jump_factors=(), interpolation_method=method)
    assert mapped.snapshot.value_representation == "zero_rate_nodes"
    assert tuple(value for _, value in mapped.snapshot.dated_values) == rates
    for value_date in (date(2016, 8, 17), date(2020, 5, 14), date(2025, 10, 7)):
        qdate = ql.Date(value_date.day, value_date.month, value_date.year)
        assert mapped.view.discount_date(value_date) == pytest.approx(
            source.discount(qdate), rel=1e-12, abs=1e-14)


def test_cubic_zero_requires_method_and_captures_continuous_node_equivalents():
    qdates = _ql_dates()
    rates = (-0.01, 0.005, 0.018, 0.024, 0.021)
    source = ql.CubicZeroCurve(
        qdates, rates, ql.Actual365Fixed(), ql.TARGET(), _interpolator("NaturalCubic"))
    with pytest.raises(ValueError, match="explicit supported ORE interpolation"):
        build_quantlib_curve_mapping(
            source, role="projection", through_date=DATES[-1],
            source_identity="missing-cubic-method", jump_factors=())
    compounded = ql.CubicZeroCurve(
        qdates, rates, ql.Actual365Fixed(), ql.TARGET(),
        _interpolator("NaturalCubic"), ql.Compounded, ql.Semiannual)
    mapped = build_quantlib_curve_mapping(
        compounded, role="projection", through_date=DATES[-1],
        source_identity="semiannual-cubic-zero", jump_factors=(),
        interpolation_method="NaturalCubic")
    continuous_nodes = tuple(float(value) for _, value in compounded.nodes())
    assert tuple(value for _, value in mapped.snapshot.dated_values) == pytest.approx(
        continuous_nodes, abs=1e-14)
    for value_date in (date(2016, 8, 17), date(2020, 5, 14), date(2025, 10, 7)):
        qdate = ql.Date(value_date.day, value_date.month, value_date.year)
        assert mapped.view.discount_date(value_date) == pytest.approx(
            compounded.discount(qdate), rel=1e-12, abs=1e-14)


def test_linear_forward_curve_maps_negative_rates_and_piecewise_curve_nodes():
    qdates = _ql_dates()
    rates = (-0.004, -0.001, 0.002, 0.006, 0.008)
    source = ql.LinearForwardCurve(qdates, rates, ql.Actual365Fixed(), ql.TARGET(), ql.Linear())
    horizon = date(2027, 2, 5)
    mapped = build_quantlib_curve_mapping(
        source, role="projection", through_date=horizon, source_identity="linear:forward",
        jump_factors=(), allow_extrapolation=True, interpolation_method="Linear")
    assert mapped.snapshot.value_representation == "forward_rate_nodes"
    assert tuple(value for _, value in mapped.snapshot.dated_values) == rates
    assert mapped.view.discount_date(date(2016, 12, 1)) > 1.0
    for value_date in (date(2016, 8, 17), date(2020, 5, 14), date(2026, 10, 7)):
        qdate = ql.Date(value_date.day, value_date.month, value_date.year)
        assert mapped.view.discount_date(value_date) == pytest.approx(
            source.discount(qdate, True), rel=1e-12, abs=1e-14)
    forward_time = (date(2020, 5, 14) - ASOF).days / 365.0
    source_forward = source.forwardRate(
        forward_time - 1e-5, forward_time + 1e-5,
        ql.Continuous, ql.Annual, True).rate()
    assert mapped.view.instantaneous_forward_time(forward_time) == pytest.approx(
        source_forward, abs=2e-7)

    helpers = []
    for period, rate in zip(("6M", "1Y", "2Y", "3Y", "4Y", "5Y"),
                            (0.010, 0.012, 0.014, 0.016, 0.018, 0.020)):
        helpers.append(ql.DepositRateHelper(
            ql.QuoteHandle(ql.SimpleQuote(rate)), ql.Period(period), 2,
            ql.TARGET(), ql.ModifiedFollowing, False, ql.Actual360()))
    piecewise = ql.PiecewiseLinearForward(
        ql.Date(ASOF.day, ASOF.month, ASOF.year), helpers, ql.Actual365Fixed(),
        [], [], ql.Linear())
    piecewise.discount(piecewise.maxDate())
    through = date(piecewise.maxDate().year(), piecewise.maxDate().month(),
                   piecewise.maxDate().dayOfMonth())
    piecewise_view = build_quantlib_curve_mapping(
        piecewise, role="projection", through_date=through,
        source_identity="piecewise:linear-forward", jump_factors=(), interpolation_method="Linear")
    check_date = date(2020, 5, 14)
    qcheck = ql.Date(check_date.day, check_date.month, check_date.year)
    assert piecewise_view.view.discount_date(check_date) == pytest.approx(
        piecewise.discount(qcheck), rel=1e-12, abs=1e-14)


@pytest.mark.parametrize("method", ["NaturalCubic", "FinancialCubic", "Hermite", "CubicSpline"])
def test_cubic_forward_curve_keeps_forward_nodes_and_extrapolation(method):
    qdates = _ql_dates()
    forwards = (-0.004, -0.001, 0.002, 0.006, 0.008)
    source = ql.CubicForwardCurve(
        qdates, forwards, ql.Actual365Fixed(), ql.TARGET(), _interpolator(method))
    horizon = date(2027, 2, 5)
    mapped = build_quantlib_curve_mapping(
        source, role="projection", through_date=horizon,
        source_identity=f"cubic-forward:{method}", allow_extrapolation=True,
        jump_factors=(), interpolation_method=method)
    assert mapped.snapshot.value_representation == "forward_rate_nodes"
    assert tuple(value for _, value in mapped.snapshot.dated_values) == forwards
    assert mapped.view.discount_date(date(2016, 12, 1)) > 1.0
    for value_date in (date(2016, 8, 17), date(2020, 5, 14), horizon):
        qdate = ql.Date(value_date.day, value_date.month, value_date.year)
        assert mapped.view.discount_date(value_date) == pytest.approx(
            source.discount(qdate, True), rel=1e-12, abs=1e-14)
    forward_time = (date(2026, 10, 7) - ASOF).days / 365.0
    source_forward = source.forwardRate(
        forward_time - 1e-5, forward_time + 1e-5,
        ql.Continuous, ql.Annual, True).rate()
    assert mapped.view.instantaneous_forward_time(forward_time) == pytest.approx(
        source_forward, abs=2e-7)


def test_piecewise_cubic_zero_reconstructs_bootstrap_nodes():
    helpers = []
    for period, rate in zip(("6M", "1Y", "2Y", "3Y", "4Y", "5Y"),
                            (0.010, 0.012, 0.014, 0.016, 0.018, 0.020)):
        helpers.append(ql.DepositRateHelper(
            ql.QuoteHandle(ql.SimpleQuote(rate)), ql.Period(period), 2,
            ql.TARGET(), ql.ModifiedFollowing, False, ql.Actual360()))
    source = ql.PiecewiseCubicZero(
        ql.Date(ASOF.day, ASOF.month, ASOF.year), helpers, ql.Actual365Fixed(),
        [], [], _interpolator("NaturalCubic"))
    source.discount(source.maxDate())
    through = date(source.maxDate().year(), source.maxDate().month(), source.maxDate().dayOfMonth())
    mapped = build_quantlib_curve_mapping(
        source, role="projection", through_date=through, source_identity="piecewise:cubic-zero",
        jump_factors=(), interpolation_method="NaturalCubic")
    value_date = date(2020, 5, 14)
    qdate = ql.Date(value_date.day, value_date.month, value_date.year)
    assert mapped.view.discount_date(value_date) == pytest.approx(
        source.discount(qdate), rel=1e-12, abs=1e-14)


def test_piecewise_log_cubic_discount_uses_explicit_ore_boundary_conditions():
    ql.Settings.instance().evaluationDate = ql.Date(ASOF.day, ASOF.month, ASOF.year)
    helpers = []
    quotes = []
    for period, rate in zip(("6M", "1Y", "2Y", "3Y", "4Y", "5Y"),
                            (0.010, 0.012, 0.014, 0.016, 0.018, 0.020)):
        quote = ql.SimpleQuote(rate)
        quotes.append(quote)
        helpers.append(ql.DepositRateHelper(
            ql.QuoteHandle(quote), ql.Period(period), 2, ql.TARGET(),
            ql.ModifiedFollowing, False, ql.Actual360()))
    method = "LogNaturalCubic"
    source = ql.PiecewiseLogCubicDiscount(
        ql.Date(ASOF.day, ASOF.month, ASOF.year), helpers, ql.Actual365Fixed(),
        [], [], _interpolator(method))
    source.discount(source.maxDate())
    max_date = source.maxDate()
    through = date(max_date.year(), max_date.month(), max_date.dayOfMonth())
    mapped = build_quantlib_curve_mapping(
        source, role="discount", through_date=through, source_identity="piecewise:log-cubic",
        jump_factors=(), interpolation_method=method)
    qdate = ql.Date(14, 5, 2020)
    assert mapped.view.discount_date(date(2020, 5, 14)) == pytest.approx(
        source.discount(qdate), rel=1e-12, abs=1e-14)
    prior = mapped.snapshot.provenance
    quotes[1].setValue(0.013)
    source.discount(source.maxDate())
    with pytest.raises(ValueError, match="source curve changed after its snapshot"):
        mapped.assert_source_unchanged(source)
    assert mapped.snapshot.provenance == prior
