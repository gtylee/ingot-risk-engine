from dataclasses import replace
from datetime import date

import QuantLib as ql
import pytest

from ingot.products import (BermudanSwaptionSpec, BermudanUnderlying, ExerciseFee,
                            price_bermudan_swaption)
from ingot.products.bermudan_swaption import _rebates, _schedules, _scheduled_fees


ASOF = date(2025, 1, 2)
EX1, EX2 = date(2026, 1, 2), date(2026, 1, 6)


def underlying(*, amortizing=False, index=None, schedule_calendar=None):
    fixed = (1e6, 8e5, 6e5, 4e5, 2e5) if amortizing else (1e6,) * 5
    floating = tuple(x for x in fixed for _ in (0, 1))
    index = ql.Euribor6M() if index is None else index
    schedule_calendar = index.fixingCalendar() if schedule_calendar is None else schedule_calendar
    return BermudanUnderlying(date(2026, 1, 9), date(2031, 1, 9), True,
                              .02, fixed, floating, index, schedule_calendar)


def contract(*, fees=(), amortizing=False, **changes):
    values = dict(underlying=underlying(amortizing=amortizing),
                  exercise_dates=(EX1, EX2), exercise_fees=fees)
    values.update(changes)
    return BermudanSwaptionSpec(**values)


def price(spec, *, asof=ASOF):
    q = ql.Date(asof.day, asof.month, asof.year)
    curve = ql.YieldTermStructureHandle(ql.FlatForward(q, .025, ql.Actual365Fixed()))
    return price_bermudan_swaption(spec, asof=asof, discount_curve=curve,
                                   forwarding_curve=curve, volatility=.01,
                                   reversion=.03)


def direct_remaining_swap_pv(spec, notice_date):
    """Independent QL cashflow sum using ORE's whole-coupon notice cutoff."""
    settings = ql.Settings.instance()
    old_date, old_at_par = settings.evaluationDate, ql.IborCoupon.usingAtParCoupons()
    settings.evaluationDate = ql.Date(ASOF.day, ASOF.month, ASOF.year)
    ql.IborCoupon.createIndexedCoupons()
    try:
        curve = ql.YieldTermStructureHandle(ql.FlatForward(settings.evaluationDate, .025,
                                                            ql.Actual365Fixed()))
        u = spec.underlying
        fixed, floating = _schedules(u, allow_resolved=True)
        index = u.index.clone(curve)
        swap = ql.NonstandardSwap(
            ql.VanillaSwap.Payer if u.payer else ql.VanillaSwap.Receiver,
            list(u.fixed_notionals), list(u.floating_notionals), fixed,
            list(u.fixed_rates) if u.fixed_rates is not None else [u.fixed_rate] * len(u.fixed_notionals),
            u.fixed_day_counter or ql.Thirty360(ql.Thirty360.BondBasis),
            floating, index,
            list(u.floating_gearings) if u.floating_gearings is not None else [1.] * len(u.floating_notionals),
            list(u.floating_spreads) if u.floating_spreads is not None else [0.] * len(u.floating_notionals),
            u.floating_day_counter or ql.Actual360(), False, False,
            u.payment_convention if u.payment_convention is not None else ql.ModifiedFollowing)
        cutoff = ql.Date(notice_date.day, notice_date.month, notice_date.year)
        fixed_pv = sum(cf.amount() * curve.discount(cf.date()) for cf in swap.fixedLeg()
                       if ql.as_coupon(cf).accrualStartDate() >= cutoff)
        floating_pv = sum(cf.amount() * curve.discount(cf.date()) for cf in swap.floatingLeg()
                          if ql.as_coupon(cf).accrualStartDate() >= cutoff)
        return floating_pv - fixed_pv if u.payer else fixed_pv - floating_pv
    finally:
        if old_at_par:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()
        settings.evaluationDate = old_date


def test_no_fee_and_fee_monotonicity_with_quantlib_rebated_exercise():
    zero = price(contract())
    fee = price(contract(fees=(ExerciseFee(500, currency="EUR"),
                               ExerciseFee(500, currency="EUR"))))
    high = price(contract(fees=(ExerciseFee(50_000, currency="EUR"),
                                ExerciseFee(50_000, currency="EUR"))))
    assert zero.option_pv > fee.option_pv > high.option_pv >= 0
    assert fee.rebates == (-500, -500)
    assert high.rebates == (-50_000, -50_000)
    short = price(contract(fees=(ExerciseFee(500, currency="EUR"),
                                 ExerciseFee(500, currency="EUR")), long=False))
    assert short.option_pv == pytest.approx(fee.option_pv, abs=1e-10)
    assert short.signed_pv == pytest.approx(-fee.signed_pv, abs=1e-10)


def test_no_fee_nonstandard_engine_matches_direct_quantlib_standard_engine():
    observed = price(contract()).option_pv
    settings = ql.Settings.instance()
    old = settings.evaluationDate
    old_at_par = ql.IborCoupon.usingAtParCoupons()
    settings.evaluationDate = ql.Date(2, 1, 2025)
    ql.IborCoupon.createIndexedCoupons()
    try:
        curve = ql.YieldTermStructureHandle(ql.FlatForward(settings.evaluationDate, .025,
                                                             ql.Actual365Fixed()))
        cal = ql.TARGET()
        start, end = ql.Date(9, 1, 2026), ql.Date(9, 1, 2031)
        def schedule(tenor):
            return ql.Schedule(start, end, ql.Period(tenor), cal, ql.ModifiedFollowing,
                               ql.ModifiedFollowing, ql.DateGeneration.Forward, False)
        index = ql.IborIndex("EUR-EURIBOR", ql.Period("6M"), 2, ql.EURCurrency(),
                             cal, ql.ModifiedFollowing, False, ql.Actual360(), curve)
        swap = ql.VanillaSwap(ql.VanillaSwap.Payer, 1e6, schedule("1Y"), .02,
                              ql.Thirty360(ql.Thirty360.BondBasis), schedule("6M"),
                              index, 0, ql.Actual360(), ql.ModifiedFollowing)
        exercise = ql.BermudanExercise([ql.Date(2, 1, 2026), ql.Date(6, 1, 2026)])
        direct = ql.Swaption(swap, exercise)
        model = ql.Gsr(curve, [], [ql.QuoteHandle(ql.SimpleQuote(.01))],
                       [ql.QuoteHandle(ql.SimpleQuote(.03))])
        direct.setPricingEngine(ql.Gaussian1dSwaptionEngine(model, 64, 7))
        assert observed == pytest.approx(direct.NPV(), abs=1e-8)
    finally:
        if old_at_par:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()
        settings.evaluationDate = old


@pytest.mark.parametrize("payer,strike,amortizing,fee", [
    (True, .02, False, 0),
    (False, .04, False, 0),
    (True, .02, True, 500),
    (False, .04, True, 500),
])
@pytest.mark.parametrize("ambient_at_par", [False, True])
def test_small_vol_matches_direct_indexed_remaining_swap_and_fee(
        payer, strike, amortizing, fee, ambient_at_par):
    old_date = ql.Settings.instance().evaluationDate
    old_at_par = ql.IborCoupon.usingAtParCoupons()
    ql.Settings.instance().evaluationDate = ql.Date(2, 1, 2025)
    if ambient_at_par:
        ql.IborCoupon.createAtParCoupons()
    else:
        ql.IborCoupon.createIndexedCoupons()
    try:
        q = ql.Settings.instance().evaluationDate
        curve = ql.YieldTermStructureHandle(ql.FlatForward(q, .025, ql.Actual365Fixed()))
        u = replace(underlying(amortizing=amortizing), payer=payer, fixed_rate=strike)
        fees = (ExerciseFee(fee, currency="EUR"),) if fee else ()
        product = contract(underlying=u, exercise_dates=(EX1,), exercise_fees=fees)
        observed = price_bermudan_swaption(product, asof=ASOF,
                                           discount_curve=curve, forwarding_curve=curve,
                                           volatility=1e-7, reversion=.03)
        assert ql.IborCoupon.usingAtParCoupons() == ambient_at_par
        cal = ql.TARGET()
        start, end = ql.Date(9, 1, 2026), ql.Date(9, 1, 2031)
        def schedule(tenor):
            return ql.Schedule(start, end, ql.Period(tenor), cal, ql.ModifiedFollowing,
                               ql.ModifiedFollowing, ql.DateGeneration.Forward, False)
        ql.IborCoupon.createIndexedCoupons()
        index = ql.IborIndex("EUR-EURIBOR", ql.Period("6M"), 2, ql.EURCurrency(),
                             cal, ql.ModifiedFollowing, False, ql.Actual360(), curve)
        swap = ql.NonstandardSwap(ql.VanillaSwap.Payer if payer else ql.VanillaSwap.Receiver,
                                  list(u.fixed_notionals), list(u.floating_notionals),
                                  schedule("1Y"), [strike] * len(u.fixed_notionals),
                                  ql.Thirty360(ql.Thirty360.BondBasis), schedule("6M"), index,
                                  [1.] * len(u.floating_notionals), [0.] * len(u.floating_notionals),
                                  ql.Actual360(), False, False, ql.ModifiedFollowing)
        swap.setPricingEngine(ql.DiscountingSwapEngine(curve))
        expected = max(float(swap.NPV()) - fee * curve.discount(ql.Date(2, 1, 2026)), 0.)
        assert abs(observed.option_pv - expected) <= 1e-5
    finally:
        if old_at_par:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()
        ql.Settings.instance().evaluationDate = old_date


def test_amortizing_underlying_and_percentage_fee_use_eligible_nominal():
    result = price(contract(amortizing=True,
                            fees=(ExerciseFee(.001, "Percentage", currency="EUR"),
                                  ExerciseFee(.001, "Percentage", currency="EUR"))))
    assert result.next_eligible_notionals == (1_000_000, 1_000_000)
    assert result.rebates == (-1000, -1000)
    absolute = price(contract(amortizing=True,
                              fees=(ExerciseFee(1000, currency="EUR"),
                                    ExerciseFee(1000, currency="EUR"))))
    assert result.option_pv == pytest.approx(absolute.option_pv, abs=1e-10)
    # ORE's next-eligible lookup and QL whole-coupon engine both support later
    # exercise into the amortizing residual swap.
    later = contract(amortizing=True, exercise_dates=(EX1, date(2027, 1, 4)),
                     exercise_fees=(ExerciseFee(.001, "Percentage", currency="EUR"),) * 2)
    fixed, floating = _schedules(later.underlying)
    assert _rebates(later, fixed, floating) == ((-1000, -800), (1e6, 8e5))
    assert price(later).option_pv >= 0


@pytest.mark.parametrize("exercise_date", [date(2026, 1, 7), date(2026, 1, 9),
                                             date(2026, 4, 1), date(2027, 1, 4)])
def test_exercise_timing_matches_independent_remaining_cashflows(exercise_date):
    spec = contract(exercise_dates=(exercise_date,))
    actual = price_bermudan_swaption(
        spec, asof=ASOF,
        discount_curve=ql.YieldTermStructureHandle(ql.FlatForward(ql.Date(2, 1, 2025), .025,
                                                                   ql.Actual365Fixed())),
        forwarding_curve=ql.YieldTermStructureHandle(ql.FlatForward(ql.Date(2, 1, 2025), .025,
                                                                     ql.Actual365Fixed())),
        volatility=1e-7, reversion=.03)
    notice = actual.notice_dates[0]
    expected = max(direct_remaining_swap_pv(spec, notice), 0.0)
    assert actual.option_pv == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("exercise_date", [EX1, EX2, date(2027, 1, 4)])
def test_notice_and_deferred_penalty_follow_resolved_ore_dates(exercise_date):
    calendar = ql.TARGET()
    fee = ExerciseFee(500.0, currency="EUR")
    spec = contract(exercise_dates=(exercise_date,), fees=(fee,), notice_days=2,
                    notice_calendar=calendar, notice_convention=ql.Following,
                    fee_settlement_days=5, fee_settlement_calendar=calendar,
                    fee_settlement_convention=ql.ModifiedFollowing)
    curve = ql.YieldTermStructureHandle(ql.FlatForward(ql.Date(2, 1, 2025), .025,
                                                       ql.Actual365Fixed()))
    result = price_bermudan_swaption(spec, asof=ASOF, discount_curve=curve,
                                     forwarding_curve=curve, volatility=1e-7, reversion=.03)
    q_exercise = ql.Date(exercise_date.day, exercise_date.month, exercise_date.year)
    expected_notice = calendar.advance(q_exercise, -2, ql.Days, ql.Following)
    expected_payment = calendar.advance(q_exercise, 5, ql.Days, ql.ModifiedFollowing)
    assert result.notice_dates == (date(expected_notice.year(), expected_notice.month(), expected_notice.dayOfMonth()),)
    assert result.rebate_payment_dates == (date(expected_payment.year(), expected_payment.month(), expected_payment.dayOfMonth()),)
    expected = max(direct_remaining_swap_pv(spec, result.notice_dates[0])
                   - 500.0 * curve.discount(expected_payment), 0.0)
    assert result.option_pv == pytest.approx(expected, abs=1e-5)


def test_zero_volatility_rejected_and_small_positive_limit_finite_with_fee():
    q = ql.Date(2, 1, 2025)
    curve = ql.YieldTermStructureHandle(ql.FlatForward(q, .025, ql.Actual365Fixed()))
    fee = contract(fees=(ExerciseFee(500, currency="EUR"),
                         ExerciseFee(500, currency="EUR")))
    with pytest.raises(ValueError, match="strictly positive volatility"):
        price_bermudan_swaption(fee, asof=ASOF, discount_curve=curve,
                               forwarding_curve=curve, volatility=0, reversion=.03)
    low = price_bermudan_swaption(fee, asof=ASOF, discount_curve=curve,
                                 forwarding_curve=curve, volatility=1e-7, reversion=.03)
    zero_fee = price_bermudan_swaption(contract(), asof=ASOF, discount_curve=curve,
                                      forwarding_curve=curve, volatility=1e-7, reversion=.03)
    assert 0 <= low.option_pv <= zero_fee.option_pv


@pytest.mark.parametrize("include_events", [False, True])
def test_exact_first_exercise_day_fails_closed_and_restores_settings(include_events):
    settings = ql.Settings.instance()
    old_date, old_events = settings.evaluationDate, settings.includeReferenceDateEvents
    settings.includeReferenceDateEvents = include_events
    try:
        with pytest.raises(ValueError, match="exercise-day or post-first-exercise"):
            price(contract(), asof=EX1)
        with pytest.raises(ValueError, match="exercise-day or post-first-exercise"):
            price(contract(), asof=date(2026, 1, 3))
        assert settings.evaluationDate == old_date
        assert settings.includeReferenceDateEvents == include_events
    finally:
        settings.evaluationDate = old_date
        settings.includeReferenceDateEvents = old_events


@pytest.mark.parametrize("changes,match", [
    ({"exercise_fraction":.5}, "full exercise"),
    ({"notice_days":2}, "notice"),
    ({"fee_settlement_days":2}, "fee settlement"),
    ({"settlement":"Cash"}, "physical OTC"),
    ({"settlement_method":"PhysicalCleared"}, "physical OTC"),
    ({"exercise_dates":(EX2, EX1)}, "strictly increasing"),
    ({"exercise_dates":(date(2031, 1, 9),)}, "maturity"),
])
def test_unrepresented_exercise_terms_rejected(changes, match):
    with pytest.raises(ValueError, match=match):
        contract(**changes)


def test_ore_fee_nodes_support_positional_and_effective_date_schedules():
    positionally_scheduled = contract(exercise_dates=(EX1, EX2, date(2026, 1, 7)), fees=(
        ExerciseFee(100.0, currency="EUR"), ExerciseFee(0.001, "Percentage", currency="EUR")))
    assert tuple((fee.amount, fee.kind) for fee in _scheduled_fees(positionally_scheduled)) == (
        (100.0, "Absolute"), (0.001, "Percentage"), (0.001, "Percentage"))
    dated = contract(exercise_dates=(EX1, EX2, date(2026, 1, 7)), fees=(
        ExerciseFee(0.001, "Percentage", currency="EUR"),
        ExerciseFee(1500.0, "Absolute", currency="EUR", start_date=date(2026, 1, 4)),
        ExerciseFee(0.0005, "Percentage", currency="EUR", start_date=date(2026, 1, 6))))
    assert tuple((fee.amount, fee.kind) for fee in _scheduled_fees(dated)) == (
        (0.001, "Percentage"), (0.0005, "Percentage"), (0.0005, "Percentage"))


def test_ambiguous_currency_and_schedule_rejected():
    with pytest.raises(ValueError, match="currency"):
        contract(fees=(ExerciseFee(100, currency="USD"),) * 2)
    broken = contract(underlying=replace(underlying(), fixed_notionals=(1e6,)))
    with pytest.raises(ValueError, match="notional vectors"):
        price(broken)


def test_non_eur_index_and_matching_explicit_fee_currency_are_supported():
    index = ql.GBPLibor(ql.Period("6M"))
    gbp_underlying = underlying(index=index, schedule_calendar=index.fixingCalendar())
    fees = (ExerciseFee(500, currency="GBP"),)
    spec = contract(underlying=gbp_underlying, exercise_dates=(EX1,), exercise_fees=fees)
    result = price(spec)
    assert result.option_pv > 0
    assert result.rebates == (-500,)


def test_missing_index_calendar_and_fee_currency_are_not_inferred():
    fixed, floating = (1e6,) * 5, (1e6,) * 10
    with pytest.raises(TypeError, match="index"):
        BermudanUnderlying(date(2026, 1, 9), date(2031, 1, 9), True,
                           .02, fixed, floating)
    with pytest.raises(TypeError, match="schedule_calendar"):
        BermudanUnderlying(date(2026, 1, 9), date(2031, 1, 9), True,
                           .02, fixed, floating, ql.Euribor6M())
    with pytest.raises(TypeError, match="currency"):
        ExerciseFee(100)


def test_reference_curve_date_and_model_inputs_rejected():
    q = ql.Date(3, 1, 2025)
    curve = ql.YieldTermStructureHandle(ql.FlatForward(q, .025, ql.Actual365Fixed()))
    with pytest.raises(ValueError, match="reference dates"):
        price_bermudan_swaption(contract(), asof=ASOF, discount_curve=curve,
                               forwarding_curve=curve, volatility=.01, reversion=.03)
    q = ql.Date(2, 1, 2025)
    curve = ql.YieldTermStructureHandle(ql.FlatForward(q, .025, ql.Actual365Fixed()))
    with pytest.raises(ValueError, match="GSR"):
        price_bermudan_swaption(contract(), asof=ASOF, discount_curve=curve,
                               forwarding_curve=curve, volatility=-.01, reversion=.03)
