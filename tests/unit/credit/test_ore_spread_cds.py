from datetime import date
from math import exp

import QuantLib as ql
import pytest

from ingot.credit.ore_spread_cds import (
    SpreadCdsCalibrationSpec,
    SpreadCdsConvention,
    SpreadQuote,
    calibrate_spread_cds,
    flat_hazard_curve,
)


def test_spread_cds_kernel_uses_typed_conventions_and_restores_ql_date():
    asof = date(2016, 2, 5)
    anchor = ql.Date.from_date(asof)
    discount = ql.FlatForward(anchor, .021, ql.Actual360())
    discount.enableExtrapolation()
    convention = SpreadCdsConvention(
        0, ql.WeekendsOnly(), ql.Quarterly, ql.ModifiedFollowing,
        ql.DateGeneration.TwentiethIMM, ql.Actual360(), True, True,
        ql.Actual360(True),
    )
    spec = SpreadCdsCalibrationSpec(
        asof, (SpreadQuote(ql.Period("1Y"), .01),), .4,
        ql.Actual365Fixed(), ql.YieldTermStructureHandle(discount), convention,
    )
    settings = ql.Settings.instance()
    current = settings.evaluationDate
    old_date = ql.Date(current.dayOfMonth(), current.month(), current.year())
    settings.evaluationDate = ql.Date(1, 1, 2030)
    try:
        result = calibrate_spread_cds(spec)
        assert settings.evaluationDate == ql.Date(1, 1, 2030)
    finally:
        settings.evaluationDate = old_date
    assert result.pillar_dates == (date(2017, 3, 20),)
    assert result.quote_residuals == pytest.approx((0.0,), abs=1e-12)
    assert result.instrument_residuals == pytest.approx((0.0,), abs=1e-12)
    assert result.pillar_survival[0] == pytest.approx(
        result.curve.survivalProbability(ql.Date(20, 3, 2017)), abs=1e-15)


def test_flat_hazard_kernel_uses_explicit_currency_free_clock():
    curve = flat_hazard_curve(date(2016, 2, 5), .01, ql.Actual365Fixed())
    assert curve.referenceDate() == ql.Date(5, 2, 2016)
    assert curve.survivalProbability(ql.Date(6, 2, 2017)) == pytest.approx(
        exp(-.01 * 367 / 365), abs=1e-15)


def test_spread_cds_kernel_freezes_all_piecewise_hazard_intervals():
    asof = date(2016, 2, 5)
    anchor = ql.Date.from_date(asof)
    discount = ql.FlatForward(anchor, .015, ql.Actual360())
    discount.enableExtrapolation()
    spec = SpreadCdsCalibrationSpec(
        asof,
        (SpreadQuote(ql.Period("2Y"), .015), SpreadQuote(ql.Period("1Y"), .01)),
        .4, ql.Actual365Fixed(), ql.YieldTermStructureHandle(discount),
        SpreadCdsConvention(0, ql.WeekendsOnly(), ql.Quarterly, ql.ModifiedFollowing,
            ql.DateGeneration.TwentiethIMM, ql.Actual360(), True, True, ql.Actual360(True)),
    )
    result = calibrate_spread_cds(spec)
    assert result.pillar_dates == tuple(sorted(result.pillar_dates))
    assert result.curve.survivalProbability(
        ql.Date.from_date(result.pillar_dates[0])) == pytest.approx(
            result.pillar_survival[0], abs=1e-14)
    assert result.curve.survivalProbability(
        ql.Date.from_date(result.pillar_dates[1])) == pytest.approx(
            result.pillar_survival[1], abs=1e-14)
    assert result.instrument_residuals == pytest.approx((0.0, 0.0), abs=1e-11)


def test_spread_quote_rejects_nonpositive_market_inputs():
    with pytest.raises(ValueError, match="positive tenor and spread"):
        SpreadQuote(ql.Period("1Y"), 0.0)
