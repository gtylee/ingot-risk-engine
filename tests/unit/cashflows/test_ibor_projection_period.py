"""Independent QuantLib coupon-pricer reference for joint-calendar dates."""
from math import exp

import QuantLib as ql
import pytest

from ingot.cashflows.ibor import ql_ibor_coupon_projection_period


@pytest.mark.parametrize("at_par", [True, False])
def test_coupon_projection_period_uses_fixing_calendar_not_index_value_date(at_par):
    asof = ql.Date(1, 12, 2026)
    dates = [asof, ql.Date(18, 1, 2027), ql.Date(19, 1, 2027),
             ql.Date(19, 4, 2027), ql.Date(1, 1, 2028)]
    dc = ql.Actual360()
    discounts = [exp(-0.02 * dc.yearFraction(asof, day)
                     - 0.012 * dc.yearFraction(asof, day) ** 2) for day in dates]
    curve = ql.DiscountCurve(dates, discounts, dc)
    index = ql.USDLibor(ql.Period("3M"), ql.YieldTermStructureHandle(curve))
    start, end = dates[1], dates[3]
    # US MLK holiday is a London fixing-calendar business day.
    with ql.SavedSettings():
        ql.Settings.instance().evaluationDate = asof
        coupon = ql.IborCoupon(end, 1.0, start, end, index.fixingDays(), index)
        pricer = ql.BlackIborCouponPricer(
            ql.OptionletVolatilityStructureHandle(), ql.BlackIborCouponPricer.Black76,
            ql.QuoteHandle(ql.SimpleQuote(1.0)), not at_par)
        coupon.setPricer(pricer)
        value, maturity, accrual = ql_ibor_coupon_projection_period(
            index, coupon.fixingDate(), coupon.accrualEndDate(),
            fixing_days=coupon.fixingDays(), at_par=at_par)
        assert value == start
        assert index.valueDate(coupon.fixingDate()) == dates[2]
        expected = (curve.discount(value) / curve.discount(maturity) - 1.0) / accrual
        assert coupon.indexFixing() == pytest.approx(expected, abs=1e-13)


def test_invalid_fixing_calendar_date_fails_closed():
    index = ql.USDLibor(ql.Period("3M"))
    with pytest.raises(ValueError, match="valid index fixing date"):
        ql_ibor_coupon_projection_period(
            index, ql.Date(17, 1, 2027), ql.Date(19, 4, 2027),
            fixing_days=index.fixingDays(), at_par=True)
