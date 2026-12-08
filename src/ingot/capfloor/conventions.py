"""Date and schedule convention conversion for cap/floor inputs."""
from __future__ import annotations
from datetime import date, datetime
import QuantLib as ql
from ingot.conventions.calendars import resolve_calendar
from ingot.conventions.daycounts import day_counter
from ingot.errors import UnsupportedInputError


def _pydate(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _qldate(value: date) -> ql.Date:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise ValueError("date values must be calendar dates")
    return ql.Date(value.day, value.month, value.year)


def _period(text: str) -> ql.Period:
    try:
        value = ql.Period(text.strip())
    except Exception as exc:
        raise UnsupportedInputError(f"unsupported cap/floor tenor {text!r}") from exc
    if value.length() <= 0:
        raise UnsupportedInputError(f"unsupported cap/floor tenor {text!r}")
    return value


def _calendar(name: str) -> ql.Calendar:
    calendar = resolve_calendar(name)
    if calendar is None:
        raise UnsupportedInputError(f"unsupported cap/floor calendar {name!r}")
    return calendar


def _convention(name: str) -> int:
    values = {"F": ql.Following, "FOLLOWING": ql.Following,
              "MF": ql.ModifiedFollowing, "MODIFIEDFOLLOWING": ql.ModifiedFollowing,
              "U": ql.Unadjusted, "UNADJUSTED": ql.Unadjusted}
    try:
        return values[name.strip().upper()]
    except KeyError as exc:
        raise UnsupportedInputError(f"unsupported cap/floor business-day convention {name!r}") from exc


def _day_counter(name: str) -> ql.DayCounter:
    # Resolve aliases once at the common source-convention boundary. The
    # optionlet implementation remains restricted to its two proven clocks.
    try:
        counter = day_counter(name)
    except ValueError as exc:
        raise UnsupportedInputError(f"unsupported cap/floor day counter {name!r}") from exc
    if counter in (ql.Actual360(), ql.Actual365Fixed()):
        return counter
    raise UnsupportedInputError(f"unsupported cap/floor day counter {name!r}")
