from datetime import date
from math import exp

import QuantLib as ql
import pytest

from ingot.funding.zero_curve import (
    DirectZeroCurveSpec,
    ZeroRatePillar,
    build_direct_zero_curve,
)


def test_direct_zero_curve_uses_resolved_day_count_calendar_and_compounding():
    asof = date(2026, 1, 5)
    spec = DirectZeroCurveSpec(
        asof, (ZeroRatePillar(ql.Period("1Y"), .02),
               ZeroRatePillar(ql.Period("10Y"), .03)),
        ql.Actual360(), ql.Actual360(), ql.Simple, ql.NoFrequency,
        ql.TARGET(), ql.TARGET(), 2, ql.Following,
    )
    result = build_direct_zero_curve(spec)
    anchor = ql.Date(5, 1, 2026)
    maturity = ql.TARGET().advance(
        ql.TARGET().advance(anchor, 2, ql.Days), ql.Period("1Y"), ql.Following)
    accrual = ql.Actual360().yearFraction(anchor, maturity)
    assert result.curve.referenceDate() == anchor
    assert result.pillar_dates[0] == date(maturity.year(), maturity.month(), maturity.dayOfMonth())
    assert result.curve.discount(maturity) == pytest.approx(1 / (1 + .02 * accrual), abs=1e-15)
    assert result.residuals == pytest.approx((0.0, 0.0), abs=2e-14)


def test_direct_zero_curve_is_currency_agnostic_and_uses_alternate_conventions():
    asof = date(2026, 1, 5)
    spec = DirectZeroCurveSpec(
        asof, (ZeroRatePillar(ql.Period("1Y"), .025),),
        ql.Actual365Fixed(), ql.Actual365Fixed(), ql.Continuous, ql.NoFrequency,
        ql.UnitedKingdom(), ql.NullCalendar(), 0, ql.ModifiedFollowing,
    )
    result = build_direct_zero_curve(spec)
    anchor = ql.Date(5, 1, 2026)
    maturity = ql.UnitedKingdom().advance(anchor, ql.Period("1Y"), ql.ModifiedFollowing)
    accrual = ql.Actual365Fixed().yearFraction(anchor, maturity)
    assert result.curve.discount(maturity) == pytest.approx(exp(-.025 * accrual), abs=1e-15)
    assert result.residuals[0] == pytest.approx(0.0, abs=2e-14)


def test_direct_zero_curve_rejects_missing_pillars_and_negative_spot_lag():
    with pytest.raises(ValueError, match="positive tenors"):
        ZeroRatePillar(ql.Period("0Y"), .01)
    with pytest.raises(ValueError, match="spot days"):
        DirectZeroCurveSpec(
            date(2026, 1, 5), (ZeroRatePillar(ql.Period("1Y"), .01),),
            ql.Actual365Fixed(), ql.Actual365Fixed(), ql.Simple, ql.NoFrequency,
            ql.TARGET(), ql.TARGET(), -1, ql.Following,
        )
