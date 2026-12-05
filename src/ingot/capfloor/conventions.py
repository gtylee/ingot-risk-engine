"""Date and schedule convention conversion for cap/floor inputs."""
from __future__ import annotations
from datetime import date, datetime
import QuantLib as ql
from ingot.adapters.ore_input import UnsupportedInputError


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
    key = name.strip().upper()
    if key == "TARGET":
        return ql.TARGET()
    if key in {"UK", "UNITEDKINGDOM"}:
        return ql.UnitedKingdom()
    raise UnsupportedInputError(f"unsupported cap/floor calendar {name!r}")


def _convention(name: str) -> int:
    values = {"F": ql.Following, "FOLLOWING": ql.Following,
              "MF": ql.ModifiedFollowing, "MODIFIEDFOLLOWING": ql.ModifiedFollowing,
              "U": ql.Unadjusted, "UNADJUSTED": ql.Unadjusted}
    try:
        return values[name.strip().upper()]
    except KeyError as exc:
        raise UnsupportedInputError(f"unsupported cap/floor business-day convention {name!r}") from exc


def _day_counter(name: str) -> ql.DayCounter:
    key = name.strip().upper().replace(" ", "")
    if key in {"A365F", "ACT/365F", "ACTUAL/365(FIXED)"}:
        return ql.Actual365Fixed()
    if key in {"A360", "ACT/360", "ACTUAL/360"}:
        return ql.Actual360()
    raise UnsupportedInputError(f"unsupported cap/floor day counter {name!r}")
