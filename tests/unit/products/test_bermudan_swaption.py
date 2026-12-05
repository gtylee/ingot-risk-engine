from dataclasses import replace
from datetime import date

import QuantLib as ql
import pytest

from ingot.products import (BermudanSwaptionSpec, BermudanUnderlying, ExerciseFee,
                            price_bermudan_swaption)


ASOF = date(2025, 1, 2)
EX1, EX2 = date(2026, 1, 2), date(2027, 1, 4)


def underlying(*, amortizing=False):
    fixed = (1e6, 8e5, 6e5, 4e5, 2e5) if amortizing else (1e6,) * 5
    floating = tuple(x for x in fixed for _ in (0, 1))
    return BermudanUnderlying(date(2026, 1, 9), date(2031, 1, 9), True,
                              .02, fixed, floating)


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


def test_no_fee_and_fee_monotonicity_with_quantlib_rebated_exercise():
    zero = price(contract())
    fee = price(contract(fees=(ExerciseFee(500), ExerciseFee(500))))
    high = price(contract(fees=(ExerciseFee(50_000), ExerciseFee(50_000))))
    assert zero.option_pv > fee.option_pv > high.option_pv >= 0
    assert fee.rebates == (-500, -500)
    assert high.rebates == (-50_000, -50_000)
    short = price(contract(fees=(ExerciseFee(500), ExerciseFee(500)), long=False))
    assert short.option_pv == pytest.approx(fee.option_pv, abs=1e-10)
    assert short.signed_pv == pytest.approx(-fee.signed_pv, abs=1e-10)


def test_no_fee_nonstandard_engine_matches_direct_quantlib_standard_engine():
    observed = price(contract()).option_pv
    settings = ql.Settings.instance()
    old = settings.evaluationDate
    settings.evaluationDate = ql.Date(2, 1, 2025)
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
        exercise = ql.BermudanExercise([ql.Date(2, 1, 2026), ql.Date(4, 1, 2027)])
        direct = ql.Swaption(swap, exercise)
        model = ql.Gsr(curve, [], [ql.QuoteHandle(ql.SimpleQuote(.01))],
                       [ql.QuoteHandle(ql.SimpleQuote(.03))])
        direct.setPricingEngine(ql.Gaussian1dSwaptionEngine(model, 64, 7))
        assert observed == pytest.approx(direct.NPV(), abs=1e-8)
    finally:
        settings.evaluationDate = old


def test_percentage_fee_uses_next_eligible_amortizing_coupon_nominal():
    result = price(contract(amortizing=True,
                            fees=(ExerciseFee(.001, "Percentage"),
                                  ExerciseFee(.001, "Percentage"))))
    assert result.next_eligible_notionals == (1_000_000, 800_000)
    assert result.rebates == (-1000, -800)
    absolute = price(contract(amortizing=True,
                              fees=(ExerciseFee(1000), ExerciseFee(800))))
    assert result.option_pv == pytest.approx(absolute.option_pv, abs=1e-10)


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
    ({"exercise_fees":(ExerciseFee(100),)}, "per exercise"),
])
def test_unrepresented_exercise_terms_rejected(changes, match):
    with pytest.raises(ValueError, match=match):
        contract(**changes)


def test_ambiguous_currency_and_schedule_rejected():
    with pytest.raises(ValueError, match="currency"):
        ExerciseFee(100, currency="USD")
    broken = contract(underlying=replace(underlying(), fixed_notionals=(1e6,)))
    with pytest.raises(ValueError, match="notional vectors"):
        price(broken)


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
