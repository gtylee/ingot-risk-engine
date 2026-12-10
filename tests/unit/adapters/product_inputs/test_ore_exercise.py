from collections import Counter
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import QuantLib as ql
import pytest

from ingot.adapters.product_inputs.ore_exercise import resolve_ore_exercise_terms
from ingot.lifecycle.exercise import (
    ExerciseSettlement,
    ExerciseStyle,
    FeeSettlementReference,
    SettlementMethod,
)


FIXTURES = Path(__file__).resolve().parents[4] / "tests" / "fixtures"
EXPOSURE_XML = FIXTURES / "ore_exposure_portfolio_swaptions.xml"
CALLABLE_XML = FIXTURES / "ore_pinned_callable_swap_bermudan.xml"
ASOF = date(2017, 2, 10)
CALENDARS = {"TARGET": ql.TARGET()}


def resolve(xml, *, asof=ASOF, calendars=CALENDARS):
    return resolve_ore_exercise_terms(xml, asof=asof, calendar_resolver=calendars.__getitem__)


def _iso(value):
    return f"{value.year():04d}-{value.month():02d}-{value.dayOfMonth():02d}"


def _option(style, dates, extra=""):
    dates_xml = "".join(f"<ExerciseDate>{day}</ExerciseDate>" for day in dates)
    return (f"<OptionData><LongShort>Long</LongShort><OptionType>Call</OptionType>"
            f"<Style>{style}</Style><ExerciseDates>{dates_xml}</ExerciseDates>{extra}</OptionData>")


def test_pinned_exposure_portfolio_covers_all_ten_european_bermudan_and_american_nodes():
    raw = EXPOSURE_XML.read_bytes()
    assert sha256(raw).hexdigest() == "fe96de15ecbec7428da5b3e12006cd03da28897f4ee4fb274b829098a5ca9d66"
    nodes = ET.fromstring(raw).findall(".//OptionData")
    terms = [resolve(node) for node in nodes]

    assert len(terms) == 10
    assert Counter(item.style for item in terms) == {
        ExerciseStyle.EUROPEAN: 6, ExerciseStyle.BERMUDAN: 2, ExerciseStyle.AMERICAN: 2,
    }
    assert Counter(item.settlement for item in terms) == {
        ExerciseSettlement.CASH: 4, ExerciseSettlement.PHYSICAL: 6,
    }
    assert Counter((item.style, len(item.exercise_dates)) for item in terms) == {
        (ExerciseStyle.EUROPEAN, 1): 6,
        (ExerciseStyle.BERMUDAN, 5): 2,
        (ExerciseStyle.AMERICAN, 2): 2,
    }
    assert all(item.settlement_method is SettlementMethod.PAR_YIELD_CURVE
               for item in terms if item.settlement is ExerciseSettlement.CASH)
    assert all(item.settlement_method is SettlementMethod.PHYSICAL_OTC
               for item in terms if item.settlement is ExerciseSettlement.PHYSICAL)

    americans = [item for item in terms if item.style is ExerciseStyle.AMERICAN]
    assert all(item.mid_coupon_exercise for item in americans)  # native OptionData default
    assert all(not item.payoff_at_expiry for item in americans)
    assert all(item.notice_dates == item.exercise_dates for item in americans)
    assert all(not item.exercise_fees for item in terms)
    callable = terms[-1]
    assert callable.notice_period.length == 0 and callable.notice_period.unit == "D"
    assert callable.notice_calendar == "TARGET"
    assert callable.fee_settlement_period.length == 5
    assert callable.fee_payment_dates == ()  # the source node has an empty ExerciseFees block


def test_pinned_callable_swap_fee_nodes_and_dates_follow_ore_source_contract():
    raw = CALLABLE_XML.read_bytes()
    assert sha256(raw).hexdigest() == "0950450fe0b6a14d5c8f8476d42c032ce9e35613f75e61c658543d72c97351d0"
    item = resolve(raw)

    assert item.style is ExerciseStyle.BERMUDAN
    assert item.exercise_dates == tuple(date.fromisoformat(value) for value in (
        "2035-09-30", "2036-09-29", "2037-09-29", "2038-09-29", "2039-09-30", "2040-09-29",
    ))
    assert item.notice_period.length == 2 and item.notice_period.unit == "D"
    assert item.notice_calendar == "TARGET" and item.notice_convention == "Following"
    assert [(fee.amount, fee.kind, fee.start_date) for fee in item.exercise_fees] == [
        (0.001, "Percentage", None),
        (15000.0, "Absolute", date(2037, 9, 29)),
        (0.0005, "Percentage", date(2039, 9, 30)),
    ]
    assert item.fee_settlement_reference is FeeSettlementReference.EXERCISE_DATE
    assert item.fee_settlement_period.length == 5
    assert item.fee_settlement_calendar == "TARGET"
    assert item.fee_settlement_convention == "ModifiedFollowing"
    for exercise, notice, payment in zip(item.exercise_dates, item.notice_dates, item.fee_payment_dates):
        exercise_ql = ql.Date(exercise.day, exercise.month, exercise.year)
        expected_notice = ql.TARGET().advance(exercise_ql, -2, ql.Days, ql.Following)
        expected_payment = ql.TARGET().advance(exercise_ql, 5, ql.Days, ql.ModifiedFollowing)
        assert notice == date.fromisoformat(_iso(expected_notice))
        assert payment == date.fromisoformat(_iso(expected_payment))


def test_european_defaults_and_notice_calendar_rules_are_explicit():
    item = resolve(_option("European", ["2030-01-07"],
                           "<NoticePeriod>2D</NoticePeriod><NoticeCalendar>TARGET</NoticeCalendar>"
                           "<NoticeConvention>F</NoticeConvention>"))
    expected = ql.TARGET().advance(ql.Date(7, 1, 2030), -2, ql.Days, ql.Following)

    assert item.notice_dates == (date.fromisoformat(_iso(expected)),)
    assert item.option_payment_dates == (date(2030, 1, 7),)
    assert item.settlement is ExerciseSettlement.CASH
    assert item.settlement_method is SettlementMethod.PAR_YIELD_CURVE
    assert item.fee_settlement_reference is FeeSettlementReference.EXERCISE_DATE
    assert not item.mid_coupon_exercise


@pytest.mark.parametrize(
    ("settlement", "method", "expected_settlement", "expected_method"),
    [
        ("C", "CollateralizedCashPrice", ExerciseSettlement.CASH,
         SettlementMethod.COLLATERALIZED_CASH_PRICE),
        ("P", "PhysicalCleared", ExerciseSettlement.PHYSICAL,
         SettlementMethod.PHYSICAL_CLEARED),
    ],
)
def test_native_settlement_aliases_and_explicit_methods_are_preserved(
    settlement, method, expected_settlement, expected_method,
):
    item = resolve(_option("European", ["2030-01-01"],
                           f"<Settlement>{settlement}</Settlement>"
                           f"<SettlementMethod>{method}</SettlementMethod>"))

    assert item.settlement is expected_settlement
    assert item.settlement_method is expected_method


def test_bermudan_contractual_dates_are_sorted_like_native_exercisebuilder():
    item = resolve(_option("Bermudan", ["2031-01-01", "2030-01-01"]))

    assert item.exercise_dates == (date(2030, 1, 1), date(2031, 1, 1))
    assert item.notice_dates == item.exercise_dates


def test_rules_based_exercise_schedule_and_payment_dates_resolve_through_quantlib():
    xml = ("<OptionData><Style>Bermudan</Style><ExerciseSchedule><Rules>"
           "<StartDate>2030-01-31</StartDate><EndDate>2030-07-31</EndDate><Tenor>3M</Tenor>"
           "<Calendar>TARGET</Calendar><Convention>Unadjusted</Convention><TermConvention>F</TermConvention>"
           "<Rule>Forward</Rule><EndOfMonth>Y</EndOfMonth></Rules></ExerciseSchedule>"
           "<PaymentData><Rules><Lag>2</Lag><Calendar>TARGET</Calendar><Convention>MF</Convention>"
           "<RelativeTo>Expiry</RelativeTo></Rules></PaymentData></OptionData>")
    item = resolve(xml)
    expected = ql.Schedule(ql.Date(31, 1, 2030), ql.Date(31, 7, 2030), ql.Period("3M"), ql.TARGET(),
                           ql.Unadjusted, ql.Following, ql.DateGeneration.Forward, True)
    expected_dates = tuple(date.fromisoformat(_iso(day)) for day in expected)
    assert item.exercise_dates == expected_dates
    assert item.option_payment_dates == tuple(
        date.fromisoformat(_iso(ql.TARGET().advance(ql.Date(day.day, day.month, day.year), 2,
                                                      ql.Days, ql.ModifiedFollowing)))
        for day in expected_dates)
    assert item.payment_relative_to.value == "Expiry"


def test_explicit_payments_and_historical_exercise_cash_obligation_are_resolved():
    xml = _option("Bermudan", ["2030-01-01", "2031-01-01"],
                  "<PaymentData><Dates><Date>2030-01-05</Date><Date>2031-01-05</Date></Dates></PaymentData>"
                  "<ExerciseData><Date>2030-02-01</Date><Price>125.5</Price></ExerciseData>")
    item = resolve(xml)
    assert item.option_payment_dates == (date(2030, 1, 5), date(2031, 1, 5))
    assert item.historical_exercise.recorded_date == date(2030, 2, 1)
    assert item.historical_exercise.matched_exercise_date == date(2031, 1, 1)
    assert item.historical_exercise.cash_amount == 125.5
    assert item.historical_exercise.cash_payment_date == date(2031, 1, 5)


def test_american_two_endpoint_interval_applies_native_asof_clamp_and_notice_fee_clock():
    asof = date(2021, 1, 1)
    extra = ("<NoticePeriod>45D</NoticePeriod><NoticeCalendar>TARGET</NoticeCalendar>"
             "<NoticeConvention>F</NoticeConvention><Settlement>Physical</Settlement>"
             "<ExerciseFees><ExerciseFee type=\"Absolute\">100</ExerciseFee></ExerciseFees>"
             "<ExerciseFeeSettlementPeriod>5D</ExerciseFeeSettlementPeriod>"
             "<ExerciseFeeSettlementCalendar>TARGET</ExerciseFeeSettlementCalendar>"
             "<ExerciseFeeSettlementConvention>MF</ExerciseFeeSettlementConvention>")
    item = resolve(_option("American", ["2020-01-02", "2025-01-02"], extra), asof=asof)

    tomorrow = asof + timedelta(days=1)
    expected_second_notice = ql.TARGET().advance(ql.Date(2, 1, 2025), -45, ql.Days, ql.Following)
    expected_first_fee_date = ql.TARGET().advance(ql.Date(tomorrow.day, tomorrow.month, tomorrow.year),
                                                  5, ql.Days, ql.ModifiedFollowing)
    assert item.exercise_dates == (date(2020, 1, 2), date(2025, 1, 2))
    assert item.effective_exercise_dates == (tomorrow, date(2025, 1, 2))
    assert item.notice_dates == (tomorrow, date.fromisoformat(_iso(expected_second_notice)))
    assert item.mid_coupon_exercise  # ORE defaults this to true for American style
    assert item.fee_settlement_reference is FeeSettlementReference.NOTICE_DATE
    assert item.fee_payment_dates[0] == date.fromisoformat(_iso(expected_first_fee_date))
    assert item.settlement_method is SettlementMethod.PHYSICAL_OTC


@pytest.mark.parametrize("field", [
    "ExercisePrices", "SettlementData",
])
def test_unrepresented_ore_exercise_fields_fail_closed(field):
    extra = f"<{field}><Unsupported>1</Unsupported></{field}>"
    with pytest.raises(ValueError, match=field):
        resolve(_option("European", ["2030-01-01"], extra))


@pytest.mark.parametrize("xml, message", [
    (_option("American", ["2030-01-01"]), "exactly two"),
    (_option("European", ["2030-01-01", "2031-01-01"]), "exactly one"),
    (_option("Bermudan", ["2030-01-01", "2030-01-01"]), "unique"),
    (_option("Bermudan", ["not-a-date"]), "YYYY-MM-DD"),
    (_option("Bermudan", ["20300101"]), "YYYY-MM-DD"),
    (_option("Bermudan", ["2030-01-01"], "<NoticePeriod>-2D</NoticePeriod>"), "period"),
    (_option("Bermudan", ["2030-01-01"], "<ExerciseFraction>0.5</ExerciseFraction>"), "partial exercise"),
    (_option("Bermudan", ["2030-01-01"], "<PayoffType>Asian</PayoffType>"), "PayoffType"),
    (_option("Bermudan", ["2030-01-01"], "<Unknown>1</Unknown>"), "unsupported ORE OptionData fields"),
    (_option("Bermudan", ["2030-01-01"],
             "<Settlement>Cash</Settlement><SettlementMethod>PhysicalOTC</SettlementMethod>"), "incompatible"),
    (_option("Bermudan", ["2030-01-01"],
             "<ExerciseFees><ExerciseFee type=\"Relative\">1</ExerciseFee></ExerciseFees>"),
     "Absolute or Percentage"),
    (_option("American", ["2030-01-01", "2031-01-01"],
             "<ExerciseFees><ExerciseFee>1</ExerciseFee><ExerciseFee>2</ExerciseFee></ExerciseFees>"),
     "exactly one exercise fee"),
    (_option("Bermudan", ["2030-01-01"], "<ExerciseFees><ExerciseFee>nan</ExerciseFee></ExerciseFees>"), "finite"),
])
def test_malformed_or_unrepresented_terms_fail_closed(xml, message):
    with pytest.raises(ValueError, match=message):
        resolve(xml)


def test_unresolved_calendar_and_malformed_xml_fail_closed():
    with pytest.raises(ValueError, match="unresolved"):
        resolve(_option("Bermudan", ["2030-01-01"], "<NoticeCalendar>NO_SUCH_CALENDAR</NoticeCalendar>"))
    with pytest.raises(ValueError, match="malformed"):
        resolve("<OptionData>")


def test_payment_date_mismatch_and_unmatched_historical_exercise_fail_closed():
    with pytest.raises(ValueError, match="align"):
        resolve(_option("Bermudan", ["2030-01-01", "2031-01-01"],
                        "<PaymentData><Dates><Date>2030-01-05</Date></Dates></PaymentData>"))
    with pytest.raises(ValueError, match="does not match"):
        resolve(_option("European", ["2030-01-01"],
                        "<ExerciseData><Date>2031-01-01</Date></ExerciseData>"))
