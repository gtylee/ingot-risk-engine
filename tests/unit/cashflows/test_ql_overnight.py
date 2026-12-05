from dataclasses import replace
from datetime import date
from math import prod

import pytest
import QuantLib as ql

from ingot.cashflows.overnight import OvernightCoupon, OvernightPeriod, value_overnight_coupon
from ingot.cashflows.ql_overnight import QlOvernightCouponSpec, value_ql_overnight_coupon

FRI, MON, TUE, WED = (date(2026, 6, d) for d in (5, 8, 9, 10))


def spec(**changes):
    values = dict(index="USD-SOFR", accrual_start=FRI, accrual_end=TUE,
                  valuation_date=MON, notional=1_000_000, forecast_zero_rate=.04)
    values.update(changes)
    return QlOvernightCouponSpec(**values)


@pytest.mark.parametrize("method", ["compounded", "averaged"])
def test_quantlib_daily_observations_weekend_amount_and_partial_accrual(method):
    out = value_ql_overnight_coupon(spec(method=method, spread=.001,
                                         payment_lag_business_days=1), {FRI: .03})
    assert out.fixing_dates == (FRI, MON)
    assert out.value_dates == (FRI, MON, TUE)
    assert out.index_fixings[0] == .03
    assert out.index_fixings[1] == pytest.approx(360 * (ql.FlatForward(
        ql.Date(8, 6, 2026), .04, ql.Actual360()).discount(ql.Date(8, 6, 2026)) /
        ql.FlatForward(ql.Date(8, 6, 2026), .04, ql.Actual360()).discount(ql.Date(9, 6, 2026)) - 1), abs=1e-12)
    assert out.observed_fixings == (FRI,)
    assert out.projected_fixings == (MON,)
    assert out.payment_date == WED
    p = OvernightCoupon("USD-SOFR", (OvernightPeriod(FRI, MON, FRI),
                                     OvernightPeriod(MON, TUE, MON)), WED,
                        1_000_000, 360, method=method, spread=.001)
    independent = value_overnight_coupon(p, MON, {FRI: .03}, {MON: out.index_fixings[1]},
                                         today_fixing="projected")
    assert out.amount == pytest.approx(independent.amount, abs=1e-7, rel=0)
    assert out.accrued_amount == pytest.approx(independent.accrued_amount, abs=1e-7, rel=0)


def test_historical_future_and_global_quantlib_state_isolated():
    settings = ql.Settings.instance()
    before = settings.evaluationDate
    assert value_ql_overnight_coupon(spec(valuation_date=FRI, today_fixing="historical"),
                                     {FRI: .025}).observed_fixings == (FRI,)
    assert value_ql_overnight_coupon(spec(valuation_date=date(2026, 6, 4)), {}).projected_fixings == (FRI, MON)
    all_past = value_ql_overnight_coupon(spec(valuation_date=WED), {FRI: .03, MON: .04})
    assert all_past.observed_fixings == (FRI, MON)
    assert all_past.amount == pytest.approx(1_000_000 * ((1 + .03 * 3 / 360) *
                                                       (1 + .04 / 360) - 1), abs=1e-7)
    assert all_past.accrued_amount == 0  # already paid at valuation
    assert settings.evaluationDate == before
    assert not ql.Sofr().hasHistoricalFixing(ql.Date(5, 6, 2026))


def test_lookback_shift_lockout_and_compounded_spread():
    base = spec(accrual_end=WED, valuation_date=date(2026, 6, 4))
    plain = value_ql_overnight_coupon(base, {})
    lookback = value_ql_overnight_coupon(replace(base, lookback_days=1), {})
    shifted = value_ql_overnight_coupon(replace(base, lookback_days=1,
                                                observation_shift=True), {})
    lockout = value_ql_overnight_coupon(replace(base, lockout_days=1), {})
    assert plain.fixing_dates == (FRI, MON, TUE)
    assert lookback.fixing_dates == (date(2026, 6, 4), FRI, MON)
    assert shifted.fixing_dates == lookback.fixing_dates
    assert shifted.amount != pytest.approx(lookback.amount, abs=1e-9)
    assert lockout.fixing_dates == (FRI, MON, MON)
    spread = .01
    compounded = value_ql_overnight_coupon(replace(base, spread=spread,
                                                    compound_spread_daily=True), {})
    fractions = (3 / 360, 1 / 360, 1 / 360)
    expected = 1_000_000 * (prod(1 + (r + spread) * dt
                                  for r, dt in zip(compounded.index_fixings, fractions)) - 1)
    assert compounded.amount == pytest.approx(expected, abs=1e-8, rel=0)


def test_reject_unrepresented_ore_policies_and_missing_fixings():
    with pytest.raises(ValueError, match="cutoff"):
        spec(rate_cutoff_days=1)
    with pytest.raises(ValueError, match="telescopic"):
        spec(telescopic_value_dates=True)
    with pytest.raises(ValueError, match="partial compounded"):
        spec(compound_spread_daily=True, spread=.01)
    with pytest.raises(ValueError, match="missing historical fixing"):
        value_ql_overnight_coupon(spec(), {})
