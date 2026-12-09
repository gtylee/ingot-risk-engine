"""Nonflat projected lookback, observation weights and cutoff semantics."""
from dataclasses import replace
from datetime import date, timedelta
from math import exp, log, prod

import pytest
import QuantLib as ql

from ingot.cashflows.native_overnight_forecast import NativeOvernightForecastSpec, value_native_overnight_forecast
from ingot.cashflows.ql_overnight import QlOvernightCouponSpec, value_ql_overnight_coupon
from ingot.errors import UnsupportedInputError

ASOF=date(2024,6,28)
START=date(2024,7,3)
END=date(2024,7,8)
# Deliberately varying one-calendar-day discounts on either side of July 4.
DAYS=[ASOF+timedelta(days=i) for i in range(17)]
DFS=[1.]
for i in range(1,len(DAYS)):
    DFS.append(DFS[-1]*exp(-(.01+.01*i)/360))
KNOTS=tuple(zip(DAYS,DFS,strict=True))


def native(spec):
    curve=ql.DiscountCurve([ql.Date.from_date(d) for d in DAYS],DFS,ql.Actual360())
    return value_native_overnight_forecast(spec,curve,payment_day_counter=ql.Actual360(),
        payment_calendar=ql.Sofr().fixingCalendar(),payment_convention=ql.Following)


def test_same_fixing_dates_different_weights_and_contractual_accrual():
    ql_spec=QlOvernightCouponSpec("USD-SOFR",START,END,ASOF,1e6,.04,lookback_days=1,
        payment_lag_business_days=2,forecast_discount_factors=KNOTS)
    unshifted=value_ql_overnight_coupon(ql_spec,{})
    shifted=value_ql_overnight_coupon(replace(ql_spec,observation_shift=True),{})
    native_spec=NativeOvernightForecastSpec("USD-SOFR",START,END,ASOF,1e6,
        lookback_days=1,payment_lag_business_days=2)
    source=native(native_spec)
    assert unshifted.fixing_dates==shifted.fixing_dates==source.observations.fixing_dates==(
        date(2024,7,2),date(2024,7,3))
    assert unshifted.interest_dates==shifted.interest_dates==(START,date(2024,7,5),END)
    assert unshifted.accrual_weights==pytest.approx((2/360,3/360))
    assert shifted.accrual_weights==source.observations.weights==pytest.approx((1/360,2/360))
    assert source.accrual_fraction==shifted.accrual_fraction==unshifted.accrual_fraction==5/360
    assert source.payment_date==shifted.payment_date==unshifted.payment_date==date(2024,7,10)
    assert source.amount==pytest.approx(shifted.amount,abs=1e-10)
    assert abs(source.amount-unshifted.amount)>10.
    for result in (shifted,unshifted):
        # Native QL normalizes by the observation weight sum, then pays
        # contractual accrual. Neither ratio should silently become the other.
        independent=(prod(1+r*w for r,w in zip(result.index_fixings,result.accrual_weights))-1)
        independent*=1e6*result.accrual_fraction/sum(result.accrual_weights)
        assert result.amount==pytest.approx(independent,abs=1e-8)


@pytest.mark.parametrize("method",["compounded","averaged"])
def test_native_cutoff_is_not_ql_lockout_on_nonflat_holiday_curve(method):
    spec=NativeOvernightForecastSpec("USD-SOFR",START,END,ASOF,1e6,method,
        lookback_days=1,rate_cutoff_days=1,payment_lag_business_days=2,
        gearing=1.2,spread=.002,payer_sign=-1)
    result=native(spec)
    values=dict(KNOTS)
    beginning,boundary,end=date(2024,7,2),date(2024,7,3),date(2024,7,5)
    # Native cutoff extrapolates the one-day forward at July 3 across the
    # July 4 holiday; repeating the July 2 fixing would be a different rate.
    ratio=values[beginning]/(values[boundary]*(values[boundary+timedelta(days=1)]/values[boundary])**2)
    index_rate=(log(ratio) if method=="averaged" else ratio-1)/(3/360)
    assert result.index_rate==pytest.approx(index_rate,abs=1e-14)
    assert result.amount==pytest.approx(-1e6*(1.2*index_rate+.002)*(5/360),abs=1e-9)
    assert result.observations.effective_fixing_dates==(beginning,beginning)
    assert result.observations.fixing_date==beginning
    if method=="compounded":
        ql_locked=value_ql_overnight_coupon(QlOvernightCouponSpec("USD-SOFR",START,END,ASOF,1e6,.04,
            lookback_days=1,observation_shift=True,lockout_days=1,gearing=1.2,spread=.002,
            payer_sign=-1,forecast_discount_factors=KNOTS),{})
        assert ql_locked.fixing_dates==result.observations.effective_fixing_dates
        assert abs(ql_locked.amount-result.amount)>100.


def test_native_forecast_rejects_historical_shifted_observations_and_bad_knots():
    base=NativeOvernightForecastSpec("USD-SOFR",START,END,ASOF,1e6)
    with pytest.raises(UnsupportedInputError,match="future fixings"):
        native(replace(base,lookback_days=4))
    with pytest.raises(UnsupportedInputError,match="exhausts"):
        native(replace(base,rate_cutoff_days=2))
    ql_spec=QlOvernightCouponSpec("USD-SOFR",START,END,ASOF,1e6,.04)
    with pytest.raises(ValueError,match="knots"):
        replace(ql_spec,forecast_discount_factors=((ASOF,1.),(END,-1.)))
