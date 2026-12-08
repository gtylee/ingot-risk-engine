from dataclasses import replace
from datetime import date
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import QuantLib as ql
import pytest

from ingot.adapters.product_inputs.ore_bermudan_swaption import resolve_ore_callable_swaption
from ingot.adapters.product_inputs.ore_exercise import resolve_ore_exercise_terms
from ingot.lifecycle.exercise import ExercisePeriod, ExerciseSettlement, SettlementMethod
from ingot.products.bermudan_swaption import _schedules
from ingot.products.exercise_aware_swaption import (
    mark_exercised_swaption,
    price_exercise_aware_swaption,
)


FIXTURES = Path(__file__).resolve().parents[3] / "tests" / "fixtures"
EXPOSURE = FIXTURES / "ore_exposure_portfolio_swaptions.xml"
PINNED_CALLABLE = FIXTURES / "ore_pinned_callable_swap_bermudan.xml"
CALENDARS = {"TARGET": ql.TARGET()}
DAY_COUNTERS = {"A360": ql.Actual360(),
                "ACT/ACT": ql.ActualActual(ql.ActualActual.ISDA)}
INDICES = {"EUR-EURIBOR-3M": ql.Euribor3M()}
ASOF = date(2016, 2, 5)


def _curve(asof, rate=0.025):
    today = ql.Date(asof.day, asof.month, asof.year)
    return ql.YieldTermStructureHandle(ql.FlatForward(today, rate, ql.Actual365Fixed()))


def _raw_exposure_callable():
    raw = EXPOSURE.read_bytes()
    assert sha256(raw).hexdigest() == "fe96de15ecbec7428da5b3e12006cd03da28897f4ee4fb274b829098a5ca9d66"
    portfolio = ET.fromstring(raw)
    trade = next(node for node in portfolio.findall("./Trade")
                 if node.get("id") == "CallableSwap")
    terms = resolve_ore_exercise_terms(
        trade.find("./CallableSwapData/OptionData"), asof=ASOF,
        calendar_resolver=CALENDARS.__getitem__,
    )
    spec = resolve_ore_callable_swaption(
        trade,
        calendar_resolver=CALENDARS.__getitem__,
        day_counter_resolver=DAY_COUNTERS.__getitem__,
        index_resolver=INDICES.__getitem__,
    )
    return spec, terms


def _trim_pinned_product_fee(*, include_fee):
    raw = PINNED_CALLABLE.read_bytes()
    assert sha256(raw).hexdigest() == "0950450fe0b6a14d5c8f8476d42c032ce9e35613f75e61c658543d72c97351d0"
    root = ET.fromstring(raw)
    trade = root.find("./Trade")
    option = trade.find("./CallableSwapData/OptionData")
    exercise_dates = option.find("ExerciseDates")
    for node in list(exercise_dates)[1:]:
        exercise_dates.remove(node)
    fees = option.find("ExerciseFees")
    if include_fee:
        for node in list(fees)[1:]:
            fees.remove(node)
    else:
        option.remove(fees)
    return ET.tostring(root), option


def _resolve(xml, option, asof):
    spec = resolve_ore_callable_swaption(
        xml,
        calendar_resolver=CALENDARS.__getitem__,
        day_counter_resolver=DAY_COUNTERS.__getitem__,
        index_resolver=INDICES.__getitem__,
    )
    terms = resolve_ore_exercise_terms(
        option, asof=asof, calendar_resolver=CALENDARS.__getitem__,
    )
    return spec, terms


def test_original_exposure_callable_prices_with_typed_european_terms_and_residual_schedule():
    spec, terms = _raw_exposure_callable()
    discount = _curve(ASOF)
    result = price_exercise_aware_swaption(
        spec.underlying, terms, long=spec.long, asof=ASOF,
        calendar_resolver=CALENDARS.__getitem__, discount_curve=discount,
        forwarding_curve=discount, volatility=0.01, reversion=0.03,
    )

    assert terms.style.value == "European"
    assert terms.exercise_dates == (date(2017, 10, 1),)
    assert result.price.notice_dates == terms.notice_dates == (date(2017, 10, 1),)
    assert result.option_pv > 0
    assert result.signed_pv == pytest.approx(-result.option_pv)
    residual = result.remaining_obligations[0]
    assert residual.exercise_date == date(2017, 10, 1)
    assert residual.notice_date == date(2017, 10, 1)
    assert len(residual.fixed_accrual_starts) == 21
    assert len(residual.floating_accrual_starts) == 84
    assert residual.fixed_accrual_starts[0] == date(2017, 10, 2)
    assert residual.floating_accrual_starts[0] == date(2017, 10, 2)
    assert all(day >= residual.notice_date for day in residual.fixed_accrual_starts)
    assert all(day >= residual.notice_date for day in residual.floating_accrual_starts)


def test_typed_fee_and_notice_terms_flow_to_one_event_bermudan_pricing():
    asof = date(2030, 1, 2)
    raw_fee, option_fee = _trim_pinned_product_fee(include_fee=True)
    raw_no_fee, option_no_fee = _trim_pinned_product_fee(include_fee=False)
    fee_spec, fee_terms = _resolve(raw_fee, option_fee, asof)
    plain_spec, plain_terms = _resolve(raw_no_fee, option_no_fee, asof)
    discount = _curve(asof)

    fee_price = price_exercise_aware_swaption(
        fee_spec.underlying, fee_terms, long=fee_spec.long, asof=asof,
        calendar_resolver=CALENDARS.__getitem__, discount_curve=discount,
        forwarding_curve=discount, volatility=1e-7, reversion=0.03,
    )
    plain_price = price_exercise_aware_swaption(
        plain_spec.underlying, plain_terms, long=plain_spec.long, asof=asof,
        calendar_resolver=CALENDARS.__getitem__, discount_curve=discount,
        forwarding_curve=discount, volatility=1e-7, reversion=0.03,
    )

    assert fee_price.price.rebates == (-10_000.0,)
    assert fee_price.price.next_eligible_notionals == (10_000_000.0,)
    assert fee_price.price.notice_dates == fee_terms.notice_dates
    assert fee_price.price.rebate_payment_dates == fee_terms.fee_payment_dates
    assert fee_price.price.option_pv < plain_price.price.option_pv
    assert len(fee_price.remaining_obligations[0].fixed_accrual_starts) == 10
    assert len(fee_price.remaining_obligations[0].floating_accrual_starts) == 40


def test_post_exercise_mark_prices_only_remaining_obligations_and_requires_fixings():
    spec, terms = _raw_exposure_callable()
    asof = date(2017, 10, 2)
    discount = _curve(asof)
    settings = ql.Settings.instance()
    old_evaluation_date = settings.evaluationDate
    marker = ql.Date(17, ql.January, 2001)
    settings.evaluationDate = marker
    try:
        with pytest.raises(ValueError, match="historical Ibor fixing required"):
            mark_exercised_swaption(
                spec.underlying, terms, exercise_date=terms.exercise_dates[0],
                long=spec.long, asof=asof, calendar_resolver=CALENDARS.__getitem__,
                discount_curve=discount, forwarding_curve=discount,
            )
        assert settings.evaluationDate == marker

        _, floating = _schedules(spec.underlying, allow_resolved=True)
        index = spec.underlying.index.clone(discount)
        q_asof = ql.Date(asof.day, asof.month, asof.year)
        first_future = next(i for i in range(len(floating) - 1)
                            if floating.calendar().adjust(floating[i + 1], ql.Unadjusted) > q_asof)
        fixing = index.fixingDate(floating[first_future])
        fixing_day = date(fixing.year(), fixing.month(), fixing.dayOfMonth())
        value = mark_exercised_swaption(
            spec.underlying, terms, exercise_date=terms.exercise_dates[0],
            long=spec.long, asof=asof, calendar_resolver=CALENDARS.__getitem__,
            discount_curve=discount, forwarding_curve=discount,
            historical_fixings={fixing_day: 0.0275},
        )
        assert settings.evaluationDate == marker
    finally:
        settings.evaluationDate = old_evaluation_date

    assert value.exercised
    assert value.exercise_date == date(2017, 10, 1)
    assert value.exercise_fee_pv == 0
    assert len(value.cashflows) == 105  # 21 fixed and 84 floating future coupons
    assert all(flow.payment_date > asof for flow in value.cashflows)
    assert sum(flow.present_value for flow in value.cashflows) == pytest.approx(value.total_pv, abs=1e-8)
    assert value.total_pv == pytest.approx(value.underlying_pv + value.exercise_fee_pv, abs=1e-12)


def test_post_exercise_mark_includes_unpaid_typed_fee_with_position_sign():
    resolution_asof = date(2030, 1, 2)
    raw, option = _trim_pinned_product_fee(include_fee=True)
    spec, terms = _resolve(raw, option, resolution_asof)
    exercise = terms.exercise_dates[0]
    asof = date(2035, 10, 2)
    discount = _curve(asof)
    _, floating = _schedules(spec.underlying, allow_resolved=True)
    index = spec.underlying.index.clone(discount)
    q_asof = ql.Date(asof.day, asof.month, asof.year)
    fixings = {}
    for i in range(len(floating) - 1):
        payment = floating.calendar().adjust(floating[i + 1], ql.ModifiedFollowing)
        fixing_date = index.fixingDate(floating[i])
        if payment > q_asof and fixing_date <= q_asof:
            fixing_day = date(fixing_date.year(), fixing_date.month(), fixing_date.dayOfMonth())
            fixings[fixing_day] = 0.025

    value = mark_exercised_swaption(
        spec.underlying, terms, exercise_date=exercise, long=spec.long, asof=asof,
        calendar_resolver=CALENDARS.__getitem__, discount_curve=discount,
        forwarding_curve=discount, historical_fixings=fixings,
    )

    fee_date = terms.fee_payment_dates[0]
    assert fee_date > asof
    assert value.exercise_fee_pv == pytest.approx(10_000 * discount.discount(
        ql.Date(fee_date.day, fee_date.month, fee_date.year)))
    fee_flows = [flow for flow in value.cashflows if flow.leg == "ExerciseFee"]
    assert len(fee_flows) == 1
    assert fee_flows[0].payment_date == fee_date
    assert fee_flows[0].amount == 10_000  # signed position is short


def test_post_exercise_mark_drops_coupon_started_before_whole_coupon_notice_cutoff():
    root = ET.fromstring(EXPOSURE.read_bytes())
    trade = next(node for node in root.findall("./Trade")
                 if node.get("id") == "CallableSwap")
    option = trade.find("./CallableSwapData/OptionData")
    option.find("./ExerciseDates/ExerciseDate").text = "2017-10-05"
    spec, terms = _resolve(ET.tostring(root), option, ASOF)
    asof = date(2017, 10, 6)

    value = mark_exercised_swaption(
        spec.underlying, terms, exercise_date=date(2017, 10, 5),
        long=spec.long, asof=asof, calendar_resolver=CALENDARS.__getitem__,
        discount_curve=_curve(asof), forwarding_curve=_curve(asof),
    )

    assert len(value.cashflows) == 103  # 20 fixed and 83 floating future coupons
    assert all(flow.fixing_date is None or flow.fixing_date > asof for flow in value.cashflows)


def test_lapsed_option_marks_zero_and_live_or_misaligned_outcomes_fail_closed():
    spec, terms = _raw_exposure_callable()
    after_expiry = date(2017, 10, 2)
    discount = _curve(after_expiry)
    lapsed = mark_exercised_swaption(
        spec.underlying, terms, exercise_date=None, long=spec.long, asof=after_expiry,
        calendar_resolver=CALENDARS.__getitem__, discount_curve=discount,
        forwarding_curve=discount,
    )
    assert not lapsed.exercised
    assert lapsed.total_pv == 0
    with pytest.raises(ValueError, match="still live"):
        mark_exercised_swaption(
            spec.underlying, terms, exercise_date=None, long=spec.long, asof=ASOF,
            calendar_resolver=CALENDARS.__getitem__, discount_curve=_curve(ASOF),
            forwarding_curve=_curve(ASOF),
        )
    with pytest.raises(ValueError, match="match a contractual exercise date"):
        mark_exercised_swaption(
            spec.underlying, terms, exercise_date=date(2017, 9, 30), long=spec.long,
            asof=after_expiry, calendar_resolver=CALENDARS.__getitem__,
            discount_curve=discount, forwarding_curve=discount,
        )


@pytest.mark.parametrize("changes, message", [
    ({"settlement": ExerciseSettlement.CASH,
      "settlement_method": SettlementMethod.PAR_YIELD_CURVE}, "physical settlement only"),
    ({"notice_period": ExercisePeriod(1, "M")}, "day periods only"),
])
def test_gsr_slice_rejects_unrepresented_settlement_and_calendar_periods(changes, message):
    spec, terms = _raw_exposure_callable()
    modified = replace(terms, **changes)
    curve = _curve(ASOF)
    with pytest.raises(ValueError, match=message):
        price_exercise_aware_swaption(
            spec.underlying, modified, long=spec.long, asof=ASOF,
            calendar_resolver=CALENDARS.__getitem__, discount_curve=curve,
            forwarding_curve=curve, volatility=0.01, reversion=0.03,
        )
