from dataclasses import replace
from datetime import date
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import QuantLib as ql
import pytest

from ingot.adapters.product_inputs.ore_bermudan_swaption import resolve_ore_callable_swaption
from ingot.adapters.product_inputs.ore_exercise import resolve_ore_exercise_terms
from ingot.lifecycle.exercise import (
    ExerciseLifecycleTerms, ExercisePeriod, ExerciseSettlement, ExerciseStyle,
    SettlementMethod,
)
from ingot.products.bermudan_swaption import _schedules, price_bermudan_swaption
from ingot.products.exercise_aware_swaption import (
    mark_exercised_swaption,
    price_exercise_aware_swaption,
)
from ingot.products.gsr_event_fee_engine import price_with_event_fee_dates
from ingot.products.swap_leg_builder import build_nonstandard_swap, coupon_legs


FIXTURE = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "ore_pinned_callable_swap_bermudan.xml"
CALENDARS = {"TARGET": ql.TARGET()}
DAY_COUNTERS = {"A360": ql.Actual360(),
                "ACT/ACT": ql.ActualActual(ql.ActualActual.ISDA)}
INDICES = {"EUR-EURIBOR-3M": ql.Euribor3M()}
ASOF = date(2030, 1, 2)


def _source():
    raw = FIXTURE.read_bytes()
    assert sha256(raw).hexdigest() == "0950450fe0b6a14d5c8f8476d42c032ce9e35613f75e61c658543d72c97351d0"
    root = ET.fromstring(raw)
    trade = root.find("./Trade")
    option = trade.find("./CallableSwapData/OptionData")
    spec = resolve_ore_callable_swaption(
        trade, calendar_resolver=CALENDARS.__getitem__,
        day_counter_resolver=DAY_COUNTERS.__getitem__, index_resolver=INDICES.__getitem__,
    )
    terms = resolve_ore_exercise_terms(
        option, asof=ASOF, calendar_resolver=CALENDARS.__getitem__,
    )
    return spec, terms, option


def _curve(asof=ASOF):
    today = ql.Date(asof.day, asof.month, asof.year)
    return ql.YieldTermStructureHandle(ql.FlatForward(today, 0.025, ql.Actual365Fixed()))


def _py_date(value):
    return date(value.year(), value.month(), value.dayOfMonth())


def _independent_deterministic_event_values(spec, terms, curve):
    """Directly discount source coupons and event fees under flat zero volatility."""
    u = spec.underlying
    fixed, floating = _schedules(u, allow_resolved=True)
    index = u.index.clone(curve)
    fixed_rates = u.fixed_rates
    gearings = u.floating_gearings
    spreads = u.floating_spreads
    sign = 1.0 if u.payer else -1.0
    # Independently mapped from the fixture's 10bp, 15k, then 5bp schedule.
    event_rebates = (-10_000.0, -9_000.0, -15_000.0, -15_000.0, -3_000.0, -2_500.0)
    values = []
    for event, notice in enumerate(terms.notice_dates):
        q_notice = ql.Date(notice.day, notice.month, notice.year)
        notice_df = curve.discount(q_notice)
        fixed_pv = 0.0
        for i, nominal in enumerate(u.fixed_notionals):
            if fixed[i] >= q_notice:
                payment = fixed.calendar().adjust(fixed[i + 1], u.payment_convention)
                amount = nominal * fixed_rates[i] * u.fixed_day_counter.yearFraction(fixed[i], fixed[i + 1])
                fixed_pv += amount * curve.discount(payment) / notice_df
        floating_pv = 0.0
        for i, nominal in enumerate(u.floating_notionals):
            if floating[i] >= q_notice:
                payment = floating.calendar().adjust(floating[i + 1], u.payment_convention)
                rate = index.fixing(index.fixingDate(floating[i]))
                amount = nominal * (gearings[i] * rate + spreads[i]) * u.floating_day_counter.yearFraction(
                    floating[i], floating[i + 1])
                floating_pv += amount * curve.discount(payment) / notice_df
        fee_date = terms.fee_payment_dates[event]
        q_fee = ql.Date(fee_date.day, fee_date.month, fee_date.year)
        value = sign * (floating_pv - fixed_pv)
        value += event_rebates[event] * curve.discount(q_fee) / notice_df
        values.append(value)
    return tuple(values)


def test_full_pinned_six_event_fees_use_actual_notice_and_payment_dates():
    spec, terms, _ = _source()
    curve = _curve()

    result = price_exercise_aware_swaption(
        spec.underlying, terms, long=spec.long, asof=ASOF,
        calendar_resolver=CALENDARS.__getitem__, discount_curve=curve,
        forwarding_curve=curve, volatility=0.01, reversion=0.03,
    )

    assert result.price.notice_dates == (
        date(2035, 9, 27), date(2036, 9, 25), date(2037, 9, 25),
        date(2038, 9, 27), date(2039, 9, 28), date(2040, 9, 27),
    )
    assert result.price.rebate_payment_dates == terms.fee_payment_dates == (
        date(2035, 10, 5), date(2036, 10, 6), date(2037, 10, 6),
        date(2038, 10, 6), date(2039, 10, 7), date(2040, 10, 5),
    )
    assert result.price.rebates == (-10_000, -9_000, -15_000, -15_000, -3_000, -2_500)
    assert result.price.next_eligible_notionals == (
        10_000_000, 9_000_000, 8_000_000, 7_000_000, 6_000_000, 5_000_000,
    )
    assert tuple(len(event.fixed_accrual_starts) for event in result.remaining_obligations) == (10, 9, 8, 7, 6, 5)
    assert tuple(len(event.floating_accrual_starts) for event in result.remaining_obligations) == (40, 36, 32, 28, 24, 20)
    assert result.option_pv > 0
    assert result.signed_pv == pytest.approx(-result.option_pv)


def test_varying_date_price_matches_independent_flat_curve_event_recursion():
    spec, terms, _ = _source()
    curve = _curve()
    expected_events = _independent_deterministic_event_values(spec, terms, curve)
    value = expected_events[-1]
    for i in range(len(expected_events) - 2, -1, -1):
        notice0 = ql.Date(terms.notice_dates[i].day, terms.notice_dates[i].month,
                          terms.notice_dates[i].year)
        notice1 = ql.Date(terms.notice_dates[i + 1].day, terms.notice_dates[i + 1].month,
                          terms.notice_dates[i + 1].year)
        continuation = value * curve.discount(notice1) / curve.discount(notice0)
        value = max(expected_events[i], continuation)
    first_notice = ql.Date(terms.notice_dates[0].day, terms.notice_dates[0].month,
                           terms.notice_dates[0].year)
    expected = value * curve.discount(first_notice)

    actual = price_exercise_aware_swaption(
        spec.underlying, terms, long=spec.long, asof=ASOF,
        calendar_resolver=CALENDARS.__getitem__, discount_curve=curve,
        forwarding_curve=curve, volatility=1e-9, reversion=0.03,
        integration_points=64,
    )

    assert actual.option_pv == pytest.approx(expected, abs=3e-5)


def test_event_fee_recursion_matches_quantlib_when_one_common_lag_applies():
    spec, _, _ = _source()
    aligned = replace(spec, notice_days=0, notice_convention=ql.Unadjusted)
    curve = _curve()
    dates = tuple(_py_date(aligned.fee_settlement_calendar.advance(
        ql.Date(day.day, day.month, day.year), aligned.fee_settlement_days,
        ql.Days, aligned.fee_settlement_convention)) for day in aligned.exercise_dates)

    quantlib = price_bermudan_swaption(
        aligned, asof=ASOF, discount_curve=curve, forwarding_curve=curve,
        volatility=0.01, reversion=0.03,
    )
    ported = price_with_event_fee_dates(
        aligned, asof=ASOF, discount_curve=curve, forwarding_curve=curve,
        volatility=0.01, reversion=0.03, fee_payment_dates=dates,
    )

    assert ported.option_pv == pytest.approx(quantlib.option_pv, abs=1e-5)
    assert ported.rebates == quantlib.rebates
    assert ported.rebate_payment_dates == quantlib.rebate_payment_dates == dates


def test_typed_single_event_fee_keeps_existing_quantlib_price_exact():
    raw = FIXTURE.read_bytes()
    root = ET.fromstring(raw)
    trade = root.find("./Trade")
    option = trade.find("./CallableSwapData/OptionData")
    dates = option.find("./ExerciseDates")
    for node in list(dates)[1:]:
        dates.remove(node)
    fees = option.find("./ExerciseFees")
    for node in list(fees)[1:]:
        fees.remove(node)
    spec = resolve_ore_callable_swaption(
        trade, calendar_resolver=CALENDARS.__getitem__,
        day_counter_resolver=DAY_COUNTERS.__getitem__, index_resolver=INDICES.__getitem__,
    )
    terms = resolve_ore_exercise_terms(
        option, asof=ASOF, calendar_resolver=CALENDARS.__getitem__,
    )
    curve = _curve()

    actual = price_exercise_aware_swaption(
        spec.underlying, terms, long=spec.long, asof=ASOF,
        calendar_resolver=CALENDARS.__getitem__, discount_curve=curve,
        forwarding_curve=curve, volatility=1e-7, reversion=0.03,
    )
    direct = price_bermudan_swaption(
        spec, asof=ASOF, discount_curve=curve, forwarding_curve=curve,
        volatility=1e-7, reversion=0.03,
    )

    assert actual.price == direct


def test_long_callable_swap_option_leg_reversal_matches_native_direction():
    root = ET.fromstring(FIXTURE.read_bytes())
    trade = root.find("./Trade")
    option = trade.find("./CallableSwapData/OptionData")
    option.find("LongShort").text = "Long"
    spec = resolve_ore_callable_swaption(
        trade, calendar_resolver=CALENDARS.__getitem__,
        day_counter_resolver=DAY_COUNTERS.__getitem__, index_resolver=INDICES.__getitem__,
    )
    terms = resolve_ore_exercise_terms(
        option, asof=ASOF, calendar_resolver=CALENDARS.__getitem__,
    )
    assert spec.underlying.payer is False  # the live swap remains receive-fixed
    assert spec.underlying.reverse_option_legs_for_long is True

    curve = _curve()
    kwargs = dict(asof=ASOF, discount_curve=curve, forwarding_curve=curve,
                  volatility=0.01, reversion=0.03,
                  fee_payment_dates=terms.fee_payment_dates)
    corrected = price_with_event_fee_dates(spec, **kwargs)
    uncorrected = price_with_event_fee_dates(
        replace(spec, underlying=replace(spec.underlying,
                                         reverse_option_legs_for_long=False)), **kwargs)
    assert corrected.option_pv == pytest.approx(83_972.61087225986, abs=1e-6)
    assert uncorrected.option_pv == pytest.approx(1_127_634.1162809082, abs=1e-6)
    assert corrected.option_pv != uncorrected.option_pv


def test_isma_stub_coupon_period_is_shared_by_gsr_and_post_exercise_mark():
    source, _, _ = _source()
    fixed, _ = _schedules(source.underlying, allow_resolved=True)
    stub = ql.Schedule(
        fixed[0], fixed[-1], ql.Period("1Y"), fixed.calendar(),
        fixed.businessDayConvention(), fixed.terminationDateBusinessDayConvention(),
        fixed.rule(), False, ql.Date(31, 1, 2036), ql.Date(),
    )
    exercise = date(2035, 10, 1)
    fixed_dc = ql.ActualActual(ql.ActualActual.ISMA)
    u = replace(
        source.underlying, fixed_schedule=stub,
        fixed_notionals=(10_000_000.0,) * (len(stub) - 1),
        fixed_rates=(0.01,) * (len(stub) - 1), fixed_rate=0.01,
        fixed_day_counter=fixed_dc,
    )
    spec = replace(source, underlying=u, exercise_dates=(exercise,),
                   exercise_fees=(), long=True)
    curve = _curve()
    fixed_leg, _ = coupon_legs(build_nonstandard_swap(
        u, stub, _schedules(u, allow_resolved=True)[1], forwarding_curve=curve,
        payer=True))
    first = fixed_leg[0]
    ql_accrual = first.accrualPeriod()
    naive_accrual = fixed_dc.yearFraction(first.accrualStartDate(), first.accrualEndDate())
    assert ql_accrual != pytest.approx(naive_accrual, abs=1e-12)
    assert first.amount() == pytest.approx(10_000_000.0 * 0.01 * ql_accrual)

    kwargs = dict(asof=ASOF, discount_curve=curve, forwarding_curve=curve,
                  volatility=0.01, reversion=0.03)
    quantlib = price_bermudan_swaption(spec, **kwargs)
    ported = price_with_event_fee_dates(
        spec, **kwargs, fee_payment_dates=(exercise,))
    assert ported.option_pv == pytest.approx(quantlib.option_pv, abs=1e-5)

    terms = ExerciseLifecycleTerms(
        style=ExerciseStyle.BERMUDAN, exercise_dates=(exercise,),
        effective_exercise_dates=(exercise,), notice_dates=(exercise,),
        notice_period=ExercisePeriod(0, "D"), notice_calendar=None,
        notice_convention="Unadjusted", settlement=ExerciseSettlement.PHYSICAL,
        settlement_method=SettlementMethod.PHYSICAL_OTC,
        option_payment_dates=(exercise,), payoff_at_expiry=False,
        mid_coupon_exercise=False, automatic_exercise=False,
    )
    after = date(2035, 10, 2)
    after_curve = _curve(after)
    mark = mark_exercised_swaption(
        u, terms, exercise_date=exercise, long=True, asof=after,
        calendar_resolver=CALENDARS.__getitem__, discount_curve=after_curve,
        forwarding_curve=after_curve,
    )
    first_fixed = next(flow for flow in mark.cashflows if flow.leg == "Fixed")
    assert first_fixed.amount == pytest.approx(-10_000_000.0 * 0.01 * ql_accrual)


def test_american_callable_xml_is_rejected_instead_of_collapsing_to_bermudan():
    root = ET.fromstring(FIXTURE.read_bytes())
    trade = root.find("./Trade")
    trade.find("./CallableSwapData/OptionData/Style").text = "American"
    with pytest.raises(ValueError, match="European or Bermudan"):
        resolve_ore_callable_swaption(
            trade, calendar_resolver=CALENDARS.__getitem__,
            day_counter_resolver=DAY_COUNTERS.__getitem__, index_resolver=INDICES.__getitem__,
        )


def test_all_six_exercised_marks_include_each_unpaid_fee_on_contract_date():
    spec, terms, _ = _source()
    fixed, floating = _schedules(spec.underlying, allow_resolved=True)
    fee_amounts = (10_000, 9_000, 15_000, 15_000, 3_000, 2_500)

    for event, exercise in enumerate(terms.exercise_dates):
        asof = date.fromordinal(exercise.toordinal() + 1)
        curve = _curve(asof)
        index = spec.underlying.index.clone(curve)
        q_asof = ql.Date(asof.day, asof.month, asof.year)
        fixings = {}
        for i in range(len(floating) - 1):
            payment = floating.calendar().adjust(floating[i + 1], spec.underlying.payment_convention)
            fixing = index.fixingDate(floating[i])
            if payment > q_asof and fixing <= q_asof:
                fixings[_py_date(fixing)] = 0.025
        mark = mark_exercised_swaption(
            spec.underlying, terms, exercise_date=exercise, long=spec.long, asof=asof,
            calendar_resolver=CALENDARS.__getitem__, discount_curve=curve,
            forwarding_curve=curve, historical_fixings=fixings,
        )
        fee_date = terms.fee_payment_dates[event]
        q_fee = ql.Date(fee_date.day, fee_date.month, fee_date.year)
        flows = [flow for flow in mark.cashflows if flow.leg == "ExerciseFee"]
        assert len(flows) == 1
        assert fee_date > asof
        assert flows[0].payment_date == fee_date
        assert flows[0].amount == fee_amounts[event]  # the position is short
        assert mark.exercise_fee_pv == pytest.approx(fee_amounts[event] * curve.discount(q_fee))
