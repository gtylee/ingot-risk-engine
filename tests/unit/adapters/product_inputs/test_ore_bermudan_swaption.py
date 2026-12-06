from dataclasses import replace
from datetime import date
from pathlib import Path

import QuantLib as ql
import pytest

from ingot.adapters.product_inputs.ore_bermudan_swaption import resolve_ore_callable_swaption
from ingot.products.bermudan_swaption import (
    _rebates,
    _schedules,
    price_bermudan_swaption,
)


FIXTURE = Path(__file__).resolve().parents[4] / "tests" / "fixtures" / "ore_callable_swap_bermudan_fees.xml"
CALENDARS = {"TARGET": ql.TARGET()}
DAY_COUNTERS = {"A360": ql.Actual360(), "ACT/ACT": ql.ActualActual(ql.ActualActual.ISDA)}
INDICES = {"EUR-EURIBOR-3M": ql.Euribor3M()}


def resolve(xml=None, *, calendars=CALENDARS, indices=INDICES):
    return resolve_ore_callable_swaption(
        FIXTURE.read_bytes() if xml is None else xml,
        calendar_resolver=calendars.__getitem__,
        day_counter_resolver=DAY_COUNTERS.__getitem__,
        index_resolver=indices.__getitem__,
    )


def test_raw_ore_callable_swap_resolves_schedules_amortization_notices_and_fee_nodes():
    spec = resolve()
    fixed, floating = _schedules(spec.underlying, allow_resolved=True)

    assert spec.long is False
    assert spec.underlying.currency == "EUR"
    assert spec.underlying.index.tenor() == ql.Period("3M")
    assert len(fixed) - 1 == 10
    assert len(floating) - 1 == 40
    assert fixed[0] == ql.Date(1, 10, 2035)
    assert floating[0] == ql.Date(28, 9, 2035)
    assert spec.underlying.fixed_day_counter.name() == "Actual/Actual (ISDA)"
    assert spec.underlying.floating_day_counter.name() == "Actual/360"
    assert spec.underlying.fixed_notionals[:3] == (10_000_000.0, 9_000_000.0, 8_000_000.0)
    assert spec.underlying.fixed_notionals[-1] == 1_000_000.0
    assert spec.underlying.floating_notionals[-1] == 1_000_000.0
    assert spec.notice_days == 2
    assert spec.fee_settlement_days == 5
    assert spec.notice_calendar.name() == "TARGET"
    assert spec.fee_settlement_calendar.name() == "TARGET"
    rebates, notionals = _rebates(spec, fixed, floating)
    assert notionals == (10_000_000, 9_000_000, 8_000_000, 7_000_000, 6_000_000, 5_000_000)
    assert rebates == (-10_000, -9_000, -15_000, -15_000, -3_000, -2_500)


def _direct_notice_value(spec, curve, notice_date):
    """Discount actual QL cashflows selected from the raw resolved schedules."""
    settings = ql.Settings.instance()
    old_date, old_coupons = settings.evaluationDate, ql.IborCoupon.usingAtParCoupons()
    settings.evaluationDate = curve.referenceDate()
    ql.IborCoupon.createIndexedCoupons()
    try:
        u = spec.underlying
        fixed, floating = _schedules(u, allow_resolved=True)
        index = u.index.clone(curve)
        swap = ql.NonstandardSwap(
            ql.VanillaSwap.Payer if u.payer else ql.VanillaSwap.Receiver,
            list(u.fixed_notionals), list(u.floating_notionals), fixed,
            list(u.fixed_rates), u.fixed_day_counter,
            floating, index, list(u.floating_gearings), list(u.floating_spreads),
            u.floating_day_counter, False, False, ql.Unadjusted)
        cutoff = ql.Date(notice_date.day, notice_date.month, notice_date.year)
        fixed_pv = sum(cf.amount() * curve.discount(cf.date()) for cf in swap.fixedLeg()
                       if ql.as_coupon(cf).accrualStartDate() >= cutoff)
        floating_pv = sum(cf.amount() * curve.discount(cf.date()) for cf in swap.floatingLeg()
                          if ql.as_coupon(cf).accrualStartDate() >= cutoff)
        return fixed_pv - floating_pv if not u.payer else floating_pv - fixed_pv
    finally:
        if old_coupons:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()
        settings.evaluationDate = old_date


def test_first_raw_exercise_reprices_with_notice_cashflows_and_fee_payment_date():
    raw = resolve()
    exercise_date = raw.exercise_dates[0]
    one_date = replace(raw, exercise_dates=(exercise_date,), exercise_fees=(raw.exercise_fees[0],))
    asof = date(2030, 1, 2)
    today = ql.Date(asof.day, asof.month, asof.year)
    curve = ql.YieldTermStructureHandle(ql.FlatForward(today, .025, ql.Actual365Fixed()))
    observed = price_bermudan_swaption(one_date, asof=asof, discount_curve=curve,
                                       forwarding_curve=curve, volatility=1e-7, reversion=.03)
    notice = raw.notice_calendar.advance(ql.Date(30, 9, 2035), -2, ql.Days, ql.Following)
    payment = raw.fee_settlement_calendar.advance(ql.Date(30, 9, 2035), 5, ql.Days,
                                                 ql.ModifiedFollowing)
    expected = max(_direct_notice_value(one_date, curve, date(notice.year(), notice.month(), notice.dayOfMonth()))
                   - 10_000.0 * curve.discount(payment), 0.0)
    assert observed.notice_dates == (date(notice.year(), notice.month(), notice.dayOfMonth()),)
    assert observed.rebate_payment_dates == (date(payment.year(), payment.month(), payment.dayOfMonth()),)
    assert observed.option_pv == pytest.approx(expected, abs=2e-6)
    assert observed.signed_pv == pytest.approx(-observed.option_pv, abs=1e-10)


def test_raw_ore_schedule_with_nonuniform_fee_lags_fails_closed():
    spec = resolve()
    fixed, floating = _schedules(spec.underlying, allow_resolved=True)
    notices = [spec.notice_calendar.advance(
        ql.Date(day.day, day.month, day.year), -spec.notice_days, ql.Days,
        spec.notice_convention) for day in spec.exercise_dates]
    payments = [spec.fee_settlement_calendar.advance(
        ql.Date(day.day, day.month, day.year), spec.fee_settlement_days, ql.Days,
        spec.fee_settlement_convention) for day in spec.exercise_dates]
    effective_lags = tuple(next(days for days in range(20)
                                if spec.fee_settlement_calendar.advance(
                                    notice, days, ql.Days,
                                    spec.fee_settlement_convention) == payment)
                           for notice, payment in zip(notices, payments))
    assert effective_lags == (6, 7, 7, 7, 7, 6)
    assert fixed[0] == ql.Date(1, 10, 2035) and floating[0] == ql.Date(28, 9, 2035)
    asof = date(2030, 1, 2)
    today = ql.Date(asof.day, asof.month, asof.year)
    curve = ql.YieldTermStructureHandle(ql.FlatForward(today, .025, ql.Actual365Fixed()))
    with pytest.raises(ValueError, match="different lags"):
        price_bermudan_swaption(spec, asof=asof, discount_curve=curve,
                                forwarding_curve=curve, volatility=.01, reversion=.03)


def test_alternate_currency_is_explicit_and_mismatches_fail_closed():
    raw = FIXTURE.read_text().replace("<Currency>EUR</Currency>", "<Currency>GBP</Currency>")
    raw = raw.replace("EUR-EURIBOR-3M", "GBP-LIBOR-3M")
    gbp = resolve(raw, indices={"GBP-LIBOR-3M": ql.GBPLibor(ql.Period("3M"))})
    assert gbp.underlying.currency == "GBP"
    assert all(fee.currency == "GBP" for fee in gbp.exercise_fees)

    mismatched = raw.replace("<Currency>GBP</Currency>", "<Currency>USD</Currency>", 1)
    with pytest.raises(ValueError, match="currencies must match"):
        resolve(mismatched, indices={"GBP-LIBOR-3M": ql.GBPLibor(ql.Period("3M"))})


def test_unsupported_notice_period_and_missing_resolver_fail_closed():
    raw = FIXTURE.read_text().replace("<NoticePeriod>2D</NoticePeriod>",
                                      "<NoticePeriod>1M</NoticePeriod>")
    with pytest.raises(ValueError, match="nonnegative day periods"):
        resolve(raw)
    with pytest.raises(ValueError, match="not resolved"):
        resolve(calendars={})


def test_unrepresented_partial_and_midcoupon_ore_terms_fail_closed():
    fractional = FIXTURE.read_text().replace(
        "<ExerciseDates>", "<ExerciseFraction>0.5</ExerciseFraction><ExerciseDates>", 1)
    with pytest.raises(ValueError, match="unsupported ORE OptionData fields"):
        resolve(fractional)
    midcoupon = FIXTURE.read_text().replace(
        "<Settlement>Physical</Settlement>",
        "<Settlement>Physical</Settlement><MidCouponExercise>true</MidCouponExercise>", 1)
    with pytest.raises(ValueError, match="MidCouponExercise is unsupported"):
        resolve(midcoupon)
