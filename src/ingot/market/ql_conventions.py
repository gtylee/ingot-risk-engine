"""Pure QuantLib calendar, date and convention utilities for market kernels."""
from __future__ import annotations

from calendar import monthrange
from datetime import date
import re

import QuantLib as ql

from ingot.conventions.calendars import resolve_simple_calendar
from ingot.domain import FXForward, RunRequest
from ingot.errors import UnsupportedInputError
from ingot.scenario_identity import canonical_day_counter


def _date(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)


def _pydate(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _continuous_day_count_time(reference_date: date, value_date: date,
                               day_counter_name: str) -> float:
    if value_date < reference_date:
        raise ValueError("scenario curve mapping cannot precede as-of")
    calendar_days = (value_date - reference_date).days
    day_counter_name = canonical_day_counter(day_counter_name)
    if day_counter_name == "ACT/360":
        return calendar_days / 360.0
    if day_counter_name == "ACT/365F":
        return calendar_days / 365.0
    if day_counter_name == "30/360-US":
        d1, d2 = reference_date.day, value_date.day
        last_feb1 = reference_date.month == 2 and d1 == monthrange(reference_date.year, 2)[1]
        last_feb2 = value_date.month == 2 and d2 == monthrange(value_date.year, 2)[1]
        if d1 == 31 or last_feb1:
            d1 = 30
        if d2 == 31 and d1 >= 30:
            d2 = 30
        if last_feb1 and last_feb2:
            d2 = 30
        return (360 * (value_date.year - reference_date.year)
                + 30 * (value_date.month - reference_date.month) + d2 - d1) / 360.0
    raise UnsupportedInputError(
        f"scenario date mapping does not support source day counter {day_counter_name!r}")


def _period(text: str) -> ql.Period:
    raw = text.strip().upper()
    pieces = re.findall(r"(\d+)([DWMY])", raw)
    if not pieces or "".join(number + unit for number, unit in pieces) != raw:
        raise UnsupportedInputError(f"unsupported tenor {text!r}")
    units = {unit for _, unit in pieces}
    if len(units) == 1:
        unit = pieces[0][1]
        length = sum(int(number) for number, _ in pieces)
        return ql.Period(length, {"D": ql.Days, "W": ql.Weeks,
                                  "M": ql.Months, "Y": ql.Years}[unit])
    if units <= {"D", "W"}:
        raise UnsupportedInputError(f"mixed day/week tenor {text!r}")
    months = sum(int(number) * (12 if unit == "Y" else 1)
                 for number, unit in pieces if unit in {"M", "Y"})
    if not units <= {"M", "Y"}:
        raise UnsupportedInputError(f"mixed month/day tenor {text!r}")
    return ql.Period(months, ql.Months)


def _calendar(name: str) -> ql.Calendar:
    normalized = name.strip().upper().replace(" ", "")
    if normalized == "TARGET":
        return ql.TARGET()
    if normalized in {"US", "UNITEDSTATES", "UNITED STATES"}:
        return ql.UnitedStates(ql.UnitedStates.Settlement)
    if normalized in {"UK", "UNITEDKINGDOM"}:
        return ql.UnitedKingdom()
    simple = resolve_simple_calendar(name)
    if simple is not None:
        return simple
    raise UnsupportedInputError(
        f"unsupported calendar {name!r}; supported calendars are TARGET, US, UK, WeekendsOnly, and NullCalendar")


def _source_calendar(name: str | None, *, fallback: ql.Calendar | None = None) -> ql.Calendar | None:
    if not name or not name.strip():
        return fallback
    names = tuple(item.strip() for item in name.split(",") if item.strip())
    if not names:
        return fallback
    calendars = [_calendar(item) for item in names]
    result = calendars[0]
    for calendar in calendars[1:]:
        result = ql.JointCalendar(result, calendar, ql.JoinHolidays)
    return result


def _bday(name: str) -> int:
    table = {"F": ql.Following, "FOLLOWING": ql.Following,
             "MF": ql.ModifiedFollowing, "MODIFIEDFOLLOWING": ql.ModifiedFollowing,
             "P": ql.Preceding, "PRECEDING": ql.Preceding,
             "U": ql.Unadjusted, "UNADJUSTED": ql.Unadjusted}
    try:
        return table[name.strip().upper()]
    except KeyError as exc:
        raise UnsupportedInputError(f"unsupported business-day convention {name!r}") from exc


def _day_counter(name: str) -> ql.DayCounter:
    normalized = name.strip().upper().replace(" ", "")
    if normalized in {"A360", "ACT/360", "ACTUAL/360"}:
        return ql.Actual360()
    if normalized in {"A365", "A365F", "ACT/365", "ACT/365F", "ACTUAL/365(FIXED)"}:
        return ql.Actual365Fixed()
    if normalized in {"30/360", "30U/360"}:
        return ql.Thirty360(ql.Thirty360.USA)
    raise UnsupportedInputError(f"unsupported day counter {name!r}")


def _fx_adjusted_value_date(request: RunRequest, trade: FXForward) -> date:
    """Return the source-resolved FX settlement date for a typed request."""
    if not request.fx_settlement_dates or trade.trade_id not in request.fx_settlement_dates:
        raise UnsupportedInputError(
            f"FX settlement date for {trade.trade_id!r} must be resolved by the ORE input adapter")
    return request.fx_settlement_dates[trade.trade_id]


__all__ = ["_date", "_pydate", "_continuous_day_count_time", "_period", "_calendar",
           "_source_calendar", "_bday", "_day_counter", "_fx_adjusted_value_date"]
