from dataclasses import replace
from datetime import date

import QuantLib as ql
import pytest

from ingot.products import (BermudanSwaptionSpec, BermudanUnderlying,
                            CoterminalResidualSpec, ExerciseFee,
                            price_coterminal_residual, residual_exercise_slices)


ASOF = date(2025, 1, 2)
FIRST = date(2026, 1, 2)
APRIL = date(2026, 4, 1)
LATER = date(2027, 1, 4)


def _curve():
    return ql.YieldTermStructureHandle(ql.FlatForward(ql.Date(2, 1, 2025),
                                                      .025, ql.Actual365Fixed()))


def _spec(*, exercises=(FIRST, APRIL, LATER), fees=(), payer=True,
          fixed_rate=.02, amortizing=False, index=None, calendar=None, **changes):
    fixed = (1e6, 8e5, 6e5, 4e5, 2e5) if amortizing else (1e6,) * 5
    floating = tuple(n for n in fixed for _ in range(2))
    index = ql.Euribor6M() if index is None else index
    calendar = ql.TARGET() if calendar is None else calendar
    underlying = BermudanUnderlying(date(2026, 1, 9), date(2031, 1, 9), payer,
                                    fixed_rate, fixed, floating,
                                    index, calendar)
    option = BermudanSwaptionSpec(underlying, exercises, fees)
    return CoterminalResidualSpec(option, **changes)


def _price(spec, *, vol=.01):
    curve = _curve()
    return price_coterminal_residual(spec, asof=ASOF, discount_curve=curve,
                                     forwarding_curve=curve, volatility=vol,
                                     reversion=.03)


def _direct_remaining_pv(spec, exercise):
    """Independent discounted cashflow sum using QL coupon dates/amounts."""
    u = spec.option.underlying
    curve = _curve()
    cal = ql.TARGET()
    start, end = ql.Date(9, 1, 2026), ql.Date(9, 1, 2031)
    def schedule(tenor):
        return ql.Schedule(start, end, ql.Period(tenor), cal, ql.ModifiedFollowing,
                           ql.ModifiedFollowing, ql.DateGeneration.Forward, False)
    old_date = ql.Settings.instance().evaluationDate
    old_coupon = ql.IborCoupon.usingAtParCoupons()
    try:
        ql.Settings.instance().evaluationDate = ql.Date(2, 1, 2025)
        ql.IborCoupon.createIndexedCoupons()
        index = ql.IborIndex("EUR-EURIBOR", ql.Period("6M"), 2, ql.EURCurrency(),
                             cal, ql.ModifiedFollowing, False, ql.Actual360(), curve)
        swap = ql.NonstandardSwap(ql.VanillaSwap.Payer if u.payer else ql.VanillaSwap.Receiver,
                                  list(u.fixed_notionals), list(u.floating_notionals),
                                  schedule("1Y"), [u.fixed_rate] * 5,
                                  ql.Thirty360(ql.Thirty360.BondBasis), schedule("6M"), index,
                                  [1.] * 10, [0.] * 10, ql.Actual360(), False, False,
                                  ql.ModifiedFollowing)
        ex = ql.Date(exercise.day, exercise.month, exercise.year)
        fixed = sum(cf.amount() * curve.discount(cf.date())
                    for cf in swap.fixedLeg() if ql.as_coupon(cf).accrualStartDate() >= ex)
        floating = sum(cf.amount() * curve.discount(cf.date())
                       for cf in swap.floatingLeg() if ql.as_coupon(cf).accrualStartDate() >= ex)
        return floating - fixed if u.payer else fixed - floating
    finally:
        if old_coupon:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()
        ql.Settings.instance().evaluationDate = old_date


def test_per_leg_resets_and_future_fixings_exclude_begun_cashflows():
    parts = residual_exercise_slices(_spec())
    assert tuple(p.exercise_date for p in parts) == (FIRST, APRIL, LATER)
    assert parts[0].fixed_coupon_count == 5 and parts[0].floating_coupon_count == 10
    assert parts[1].first_fixed_start == date(2027, 1, 11)
    assert parts[1].first_floating_start == date(2026, 7, 9)
    assert parts[1].first_floating_fixing == date(2026, 7, 7)
    assert parts[1].fixed_coupon_count == 4 and parts[1].floating_coupon_count == 9
    assert all(p.first_floating_fixing > p.exercise_date for p in parts)


@pytest.mark.parametrize("exercise", (FIRST, APRIL, LATER))
@pytest.mark.parametrize("payer,strike", ((True, .02), (False, .04)))
def test_each_exercise_payoff_matches_independent_remaining_cashflows(exercise, payer, strike):
    spec = _spec(exercises=(exercise,), payer=payer, fixed_rate=strike)
    actual = _price(spec, vol=1e-7)
    expected = max(_direct_remaining_pv(spec, exercise), 0.)
    assert actual.option_pv == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("exercise", (FIRST, APRIL, LATER))
def test_each_exercise_fee_payoff_matches_independent_discounted_rebate(exercise):
    spec = _spec(exercises=(exercise,), fees=(ExerciseFee(.001, "Percentage", currency="EUR"),),
                 amortizing=True)
    actual = _price(spec, vol=1e-7)
    nominal = actual.exercise_slices[0].next_fee_nominal
    q_exercise = ql.Date(exercise.day, exercise.month, exercise.year)
    expected = max(_direct_remaining_pv(spec, exercise)
                   - .001 * nominal * _curve().discount(q_exercise), 0.)
    assert actual.option_pv == pytest.approx(expected, abs=1e-5)


def test_backward_induction_dominates_each_single_exercise_and_fee_nominal():
    fees = (ExerciseFee(.001, "Percentage", currency="EUR"),) * 3
    spec = _spec(fees=fees, amortizing=True)
    full = _price(spec)
    singles = [_price(_spec(exercises=(day,), fees=(fee,), amortizing=True))
               for day, fee in zip(spec.option.exercise_dates, fees)]
    assert full.option_pv + 1e-8 >= max(x.option_pv for x in singles)
    assert tuple(x.next_fee_nominal for x in full.exercise_slices) == (1e6, 1e6, 8e5)
    assert tuple(x.rebate for x in full.exercise_slices) == (-1000, -1000, -800)
    no_fee = _price(_spec(amortizing=True))
    assert no_fee.option_pv >= full.option_pv
    short = _price(CoterminalResidualSpec(replace(spec.option, long=False)))
    assert short.signed_pv == pytest.approx(-full.signed_pv, abs=1e-10)


@pytest.mark.parametrize("changes,match", [
    ({"cancellation":True}, "cancellation"),
    ({"accrued_obligations":"included"}, "separate"),
    ({"exercise_history":(FIRST,)}, "history"),
])
def test_separate_live_obligations_and_cancellation_fail_closed(changes, match):
    with pytest.raises(ValueError, match=match):
        _spec(**changes)


@pytest.mark.parametrize("changes,match", [
    ({"exercise_fraction":.5}, "full exercise"),
    ({"notice_days":2}, "notice"),
    ({"settlement":"Cash"}, "physical OTC"),
    ({"fee_settlement_days":1}, "fee settlement"),
])
def test_partial_notice_and_settlement_terms_fail_closed(changes, match):
    with pytest.raises(ValueError, match=match):
        CoterminalResidualSpec(replace(_spec().option, **changes))


def test_prior_floating_fixing_and_exact_day_fail_closed():
    with pytest.raises(ValueError, match="future at exercise"):
        residual_exercise_slices(_spec(exercises=(date(2026, 7, 8),)))
    spec = _spec()
    curve = ql.YieldTermStructureHandle(ql.FlatForward(ql.Date(2, 1, 2026),
                                                       .025, ql.Actual365Fixed()))
    with pytest.raises(ValueError, match="exercise day/history"):
        price_coterminal_residual(spec, asof=FIRST, discount_curve=curve,
                                 forwarding_curve=curve, volatility=.01,
                                 reversion=.03)


def test_residual_uses_explicit_non_eur_index_and_rejects_unsupported_tenor():
    index = ql.GBPLibor(ql.Period("6M"))
    calendar = index.fixingCalendar()
    spec = _spec(index=index, calendar=calendar)
    parts = residual_exercise_slices(spec)
    scheduled = ql.Date(9, 1, 2026)
    assert spec.option.underlying.currency == "GBP"
    assert parts[0].first_floating_fixing == date(
        index.fixingDate(scheduled).year(), index.fixingDate(scheduled).month(),
        index.fixingDate(scheduled).dayOfMonth())
    assert index.fixingDate(scheduled) != ql.Euribor6M().fixingDate(scheduled)
    assert _price(spec).option_pv >= 0

    three_month = _spec(index=ql.Euribor3M(), calendar=ql.TARGET())
    with pytest.raises(ValueError, match="explicit six-month Ibor index"):
        residual_exercise_slices(three_month)
