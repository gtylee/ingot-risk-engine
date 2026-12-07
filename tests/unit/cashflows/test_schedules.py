from __future__ import annotations

from datetime import date

import QuantLib as ql
import pytest

from ingot.cashflows.schedules import ScheduleTerms, _calendar, compile_schedule


@pytest.mark.parametrize(
    ("alias", "expected"),
    [
        ("EUR", ql.TARGET), ("EUTA", ql.TARGET), ("TGT", ql.TARGET),
        ("GBP", ql.UnitedKingdom), ("GBLO", ql.UnitedKingdom), ("UK", ql.UnitedKingdom),
        ("CHF", ql.Switzerland), ("ZUB", ql.Switzerland),
        ("JPY", ql.Japan), ("JP", ql.Japan),
        ("RUB", ql.Russia), ("SS", ql.Sweden),
        ("US", lambda: ql.UnitedStates(ql.UnitedStates.Settlement)),
        ("USNY", lambda: ql.UnitedStates(ql.UnitedStates.Settlement)),
        ("US-FED", lambda: ql.UnitedStates(ql.UnitedStates.FederalReserve)),
        ("US-GOV", lambda: ql.UnitedStates(ql.UnitedStates.GovernmentBond)),
        ("US-SOFR", lambda: ql.UnitedStates(ql.UnitedStates.SOFR)),
    ],
)
def test_ore_named_calendar_aliases_match_quantlib(alias, expected):
    assert _calendar(alias).name() == expected().name()


def test_ore_joint_calendar_tokens_default_to_join_holidays():
    actual = _calendar("JoinBusinessDays(ZUB,UK)")
    expected = ql.JointCalendar([ql.Switzerland(), ql.UnitedKingdom()])
    join_business_days = ql.JointCalendar(
        [ql.Switzerland(), ql.UnitedKingdom()], ql.JoinBusinessDays,
    )
    swiss_national_day = ql.Date(1, ql.August, 2024)
    assert actual.name() == expected.name()
    assert _calendar("ZUB,UK").name() == expected.name()
    assert not actual.isBusinessDay(swiss_national_day)
    assert join_business_days.isBusinessDay(swiss_national_day)


def test_us_calendar_aliases_keep_distinct_market_conventions():
    actual = {
        name: _calendar(name).name()
        for name in ("USNY", "US-FED", "US-GOV", "US-SOFR")
    }
    assert actual["USNY"] == _calendar("US").name()
    assert len(set(actual.values())) == 4


def _terms(payment_lag: int) -> ScheduleTerms:
    return ScheduleTerms(
        date(2024, 1, 31), date(2024, 7, 31), "6M", "TARGET",
        "MF", "MF", "Forward", False, payment_lag, "ZUB,UK", "MF",
        "Actual/360", 1_000_000.0, False, index_name="EUR-EURIBOR-6M",
    )


def test_payment_lag_moves_payment_date_without_shifting_accrual_or_fixing_dates():
    no_lag = compile_schedule(_terms(0))[0]
    one_business_day = compile_schedule(_terms(1))[0]

    assert no_lag.payment_date == date(2024, 7, 31)
    assert one_business_day.payment_date == date(2024, 8, 2)
    assert one_business_day.payment_date != date(2024, 8, 1)
    assert one_business_day.accrual_start == no_lag.accrual_start
    assert one_business_day.accrual_end == no_lag.accrual_end
    assert one_business_day.index_dates == no_lag.index_dates


def test_explicit_fixing_days_use_selected_index_calendar():
    terms = ScheduleTerms(
        date(2024, 1, 8), date(2025, 1, 8), "6M", "JP", "MF", "MF",
        "Forward", False, 0, "JP", "MF", "ACT/360", 1_000_000, False,
        index_name="JPY-LIBOR-6M", fixing_days=0,
    )
    coupon = compile_schedule(terms)[0]
    # The JP schedule adjusts the Japan holiday on Jan 8 to Jan 9; ORE's
    # JPY LIBOR parser uses QuantLib's London fixing calendar.
    assert coupon.index_dates.fixing_date == date(2024, 1, 9)
    assert coupon.index_dates.convention.fixing_calendar == "London stock exchange"
