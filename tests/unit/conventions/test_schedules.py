from datetime import date

import QuantLib as ql
import pytest

from ingot.cashflows.schedules import ScheduleTerms, compile_schedule
from ingot.conventions.daycounts import day_counter, year_fraction


def terms(**changes):
    data = dict(start=date(2025, 1, 2), end=date(2025, 7, 2), tenor="6M",
                calendar="TARGET", convention="MF", term_convention="MF",
                rule="Forward", end_of_month=False, payment_lag=2,
                payment_calendar="US", payment_convention="F",
                coupon_day_count="ACT/360", notional=1_000_000,
                payer=True, fixed_rate=0.02)
    data.update(changes)
    return ScheduleTerms(**data)


def test_hand_dcf_signed_payment_and_us_holiday_payment_lag():
    row, = compile_schedule(terms())
    assert (row.unadjusted_start, row.unadjusted_end) == (date(2025, 1, 2), date(2025, 7, 2))
    assert row.coupon_accrual == pytest.approx(181 / 360)
    assert row.payment_date == date(2025, 7, 7)  # July 4 is a US holiday.
    assert row.signed_amount() == pytest.approx(-1_000_000 * 0.02 * 181 / 360)


@pytest.mark.parametrize("calendar", ["TARGET", "UK", "US"])
@pytest.mark.parametrize("rule", ["Forward", "Backward"])
def test_schedule_matches_independent_quantlib_calendar_and_rule(calendar, rule):
    spec = terms(start=date(2025, 1, 31), end=date(2026, 1, 31), tenor="3M",
                 calendar=calendar, payment_calendar=calendar,
                 payment_lag=1, end_of_month=True, rule=rule)
    rows = compile_schedule(spec)
    cal = {"TARGET": ql.TARGET(), "UK": ql.UnitedKingdom(),
           "US": ql.UnitedStates(ql.UnitedStates.Settlement)}[calendar]
    reference = ql.Schedule(ql.Date(31, 1, 2025), ql.Date(31, 1, 2026),
                            ql.Period("3M"), cal, ql.ModifiedFollowing,
                            ql.ModifiedFollowing,
                            ql.DateGeneration.Forward if rule == "Forward" else ql.DateGeneration.Backward,
                            True)
    def py(d):
        return date(d.year(), d.month(), d.dayOfMonth())
    assert [(r.accrual_start, r.accrual_end) for r in rows] == [
        (py(a), py(b)) for a, b in zip(reference, list(reference)[1:])]
    assert [r.payment_date for r in rows] == [
        py(cal.advance(end, 1, ql.Days, ql.Following)) for end in list(reference)[1:]]


def test_swiss_calendar_matches_independent_quantlib_holiday_adjustment():
    spec = terms(start=date(2025, 2, 1), end=date(2025, 8, 1), tenor="6M",
                 calendar="CHF", convention="F", term_convention="F",
                 payment_lag=0, payment_calendar="CHF", payment_convention="F")
    rows = compile_schedule(spec)
    swiss = ql.Switzerland()
    start, end = ql.Date(1, 2, 2025), ql.Date(1, 8, 2025)
    reference = ql.Schedule(start, end, ql.Period("6M"), swiss, ql.Following,
                            ql.Following, ql.DateGeneration.Forward, False)
    py = lambda d: date(d.year(), d.month(), d.dayOfMonth())
    assert swiss.isHoliday(end)
    assert py(end) == date(2025, 8, 1)
    assert py(swiss.adjust(end, ql.Following)) == date(2025, 8, 4)
    assert [row.accrual_end for row in rows] == [py(day) for day in list(reference)[1:]]


@pytest.mark.parametrize("first,last", [(date(2025, 3, 10), None),
                                         (None, date(2025, 10, 10))])
def test_explicit_short_or_long_stub_keeps_unadjusted_dates(first, last):
    rows = compile_schedule(terms(start=date(2025, 1, 10), end=date(2026, 1, 10),
                                  tenor="6M", first_date=first,
                                  next_to_last_date=last, payment_lag=0,
                                  payment_calendar="TARGET"))
    unadjusted = [rows[0].unadjusted_start] + [r.unadjusted_end for r in rows]
    assert first in unadjusted if first else last in unadjusted
    assert all(r.coupon_accrual > 0 for r in rows)


@pytest.mark.parametrize("input_rule,canonical,ql_rule", [
    (" Forward ", "Forward", ql.DateGeneration.Forward),
    (" bAcKwArD ", "Backward", ql.DateGeneration.Backward),
])
def test_rule_normalization_preserves_irregular_stub_dates(input_rule, canonical, ql_rule):
    spec = terms(start=date(2025, 1, 10), end=date(2026, 2, 17),
                 tenor="6M", rule=input_rule, payment_lag=0,
                 payment_calendar="TARGET")
    assert spec.rule == canonical
    rows = compile_schedule(spec)
    reference = ql.Schedule(ql.Date(10, 1, 2025), ql.Date(17, 2, 2026),
                            ql.Period("6M"), ql.NullCalendar(), ql.Unadjusted,
                            ql.Unadjusted, ql_rule, False)
    reference_dates = [date(d.year(), d.month(), d.dayOfMonth()) for d in reference]
    assert [rows[0].unadjusted_start] + [r.unadjusted_end for r in rows] == reference_dates


def test_invalid_schedule_rule_fails_at_construction():
    with pytest.raises(ValueError, match="forward and backward"):
        terms(rule="Twentieth")


def test_eom_and_payment_calendar_are_distinct_from_schedule_dates():
    rows = compile_schedule(terms(start=date(2025, 1, 31), end=date(2025, 7, 31),
                                  tenor="3M", end_of_month=True, payment_lag=0,
                                  payment_calendar="UK"))
    assert rows[0].unadjusted_end == date(2025, 4, 30)
    assert rows[-1].unadjusted_end == date(2025, 7, 31)
    assert rows[-1].payment_date == date(2025, 7, 31)


def test_float_schedule_separates_fixing_value_maturity_coupon_and_payment():
    row, = compile_schedule(terms(start=date(2025, 1, 6), end=date(2025, 4, 6),
                                   tenor="3M", fixed_rate=None,
                                   index_name="EUR-EURIBOR-6M", payer=False, spread=0.001,
                                   coupon_day_count="ACT/365F"))
    assert row.index_dates.fixing_date == date(2025, 1, 2)
    assert row.index_dates.value_date == row.accrual_start
    assert row.index_dates.maturity_date != row.accrual_end
    assert row.index_dates.index_accrual != row.coupon_accrual
    assert row.payment_date > row.accrual_end
    assert row.signed_amount(0.03) == pytest.approx(
        1_000_000 * row.coupon_accrual * 0.031)


def test_daycount_aliases_and_unsupported_material_inputs():
    start, end = date(2024, 1, 1), date(2025, 1, 1)
    assert year_fraction("ACT/360", start, end) == pytest.approx(366 / 360)
    assert year_fraction("A365F", start, end) == pytest.approx(366 / 365)
    assert year_fraction("30/360", start, end) == pytest.approx(
        ql.Thirty360(ql.Thirty360.USA).yearFraction(ql.Date(1, 1, 2024), ql.Date(1, 1, 2025)))
    assert day_counter("30E/360").name() == ql.Thirty360(ql.Thirty360.European).name()
    with pytest.raises(ValueError, match="unsupported day count"):
        year_fraction("ACT/365L", start, end)
    with pytest.raises(ValueError, match="unsupported"):
        compile_schedule(terms(), dated_notionals={date(2025, 3, 1): 2_000_000})
    with pytest.raises(ValueError, match="unsupported calendar"):
        terms(calendar="NO_SUCH_CALENDAR")



@pytest.mark.parametrize("alias", ["A365", "A365F", "ACT/365", "ACT/365F", "Actual/365 (Fixed)"])
def test_capfloor_shared_actual365fixed_aliases(alias):
    from ingot.capfloor.conventions import _day_counter
    expected = ql.Actual365Fixed()
    actual = _day_counter(alias)
    assert actual == expected
    assert actual.yearFraction(ql.Date(1, 1, 2024), ql.Date(1, 1, 2025)) == 366 / 365


def test_capfloor_other_daycounter_families_remain_fail_closed():
    from ingot.capfloor.conventions import _day_counter
    with pytest.raises(ValueError, match="unsupported cap/floor day counter"):
        _day_counter("30/360")
