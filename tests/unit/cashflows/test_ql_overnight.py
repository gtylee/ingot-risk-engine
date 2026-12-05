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


@pytest.mark.parametrize("spread,compound", [(0, False), (.01, False), (.01, True)])
@pytest.mark.parametrize("lag,asof,expected_accrued", [
    (0, TUE, True), (0, WED, False),
    (1, TUE, True), (1, WED, True), (1, date(2026, 6, 11), False),
])
def test_accrued_amount_includes_payment_date_then_clears(spread, compound, lag,
                                                          asof, expected_accrued):
    out = value_ql_overnight_coupon(
        spec(valuation_date=asof, spread=spread, compound_spread_daily=compound,
             payment_lag_business_days=lag), {FRI: .03, MON: .04})
    assert out.payment_date == (TUE if lag == 0 else WED)
    assert out.accrued_amount == pytest.approx(out.amount if expected_accrued else 0,
                                               abs=1e-10, rel=0)


@pytest.mark.parametrize("spread,compound", [(0, False), (.01, False), (.01, True)])
def test_following_adjusted_weekend_payment_boundary(spread, compound):
    saturday, monday, tuesday = date(2026, 6, 13), date(2026, 6, 15), date(2026, 6, 16)
    history = {FRI: .03, MON: .04, TUE: .04, WED: .04,
               date(2026, 6, 11): .04, date(2026, 6, 12): .04}
    base = spec(accrual_end=saturday, valuation_date=saturday,
                spread=spread, compound_spread_daily=compound)
    at_end = value_ql_overnight_coupon(replace(base, valuation_date=saturday), history)
    on_pay = value_ql_overnight_coupon(replace(base, valuation_date=monday), history)
    after_pay = value_ql_overnight_coupon(replace(base, valuation_date=tuesday), history)
    assert at_end.payment_date == on_pay.payment_date == after_pay.payment_date == monday
    assert at_end.accrued_amount == pytest.approx(at_end.amount, abs=1e-10, rel=0)
    assert on_pay.accrued_amount == pytest.approx(on_pay.amount, abs=1e-10, rel=0)
    assert after_pay.accrued_amount == 0


def test_nonzero_daily_spread_partial_accrual_rejected():
    with pytest.raises(ValueError, match="partial compounded-spread"):
        spec(valuation_date=MON, spread=.01, compound_spread_daily=True)
