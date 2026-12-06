"""Resolve the ORE Exposure process calendar and source adjustments."""
from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.errors import UnsupportedInputError


def parse_source_date(value: str, label: str) -> date:
    try:
        if len(value) == 8 and value.isdigit():
            return datetime.strptime(value, "%Y%m%d").date()
        return date.fromisoformat(value)
    except ValueError as exc:
        raise UnsupportedInputError(f"invalid ORE {label} date {value!r}") from exc


def resolve_process_calendar(tokens: tuple[str, ...], asof: date, grid_input, adjustments):
    source_calendars = {
        "EUR": ql.TARGET,
        "USD": lambda: ql.UnitedStates(ql.UnitedStates.Settlement),
        "GBP": ql.UnitedKingdom,
        "CHF": ql.Switzerland,
    }
    q_asof = ql.Date(asof.day, asof.month, asof.year)
    null_calendar = ql.NullCalendar()
    if grid_input.kind == "uniform":
        assert grid_input.count is not None and grid_input.spacing is not None
        unit = {"D": ql.Days, "W": ql.Weeks, "M": ql.Months, "Y": ql.Years}[grid_input.spacing.unit]
        amount = grid_input.spacing.amount * grid_input.count
        period = ql.Period(amount * (3 if unit == ql.Days else 1), unit)
    else:
        periods = grid_input.periods
        if not periods:
            raise UnsupportedInputError("explicit ORE simulation grid is empty")
        period = None
        for item in periods:
            unit = {"D": ql.Days, "W": ql.Weeks, "M": ql.Months, "Y": ql.Years}[item.unit]
            candidate = null_calendar.advance(q_asof, ql.Period(item.amount, unit), ql.Following, False)
            if period is None or candidate > null_calendar.advance(q_asof, period, ql.Following, False):
                period = ql.Period(item.amount, unit)
    end = null_calendar.advance(q_asof, period, ql.Following, False) + 370
    start = ql.Date(q_asof.dayOfMonth(), q_asof.month(), max(1901, q_asof.year() - 1))
    adjusted = {name: (set(holidays), set(business)) for name, holidays, business in adjustments}
    result = []
    for token in tokens:
        key = token.strip().upper()
        constructor = source_calendars.get(key)
        if constructor is None:
            raise UnsupportedInputError(f"ORE simulation calendar {token!r} is outside the supported source scope")
        base = constructor()
        bespoke = ql.BespokeCalendar(token)
        bespoke.addWeekend(ql.Saturday)
        bespoke.addWeekend(ql.Sunday)
        for ordinal in range(start.serialNumber(), end.serialNumber() + 1):
            day = ql.Date(ordinal)
            if base.isHoliday(day) and not base.isWeekend(day.weekday()):
                bespoke.addHoliday(day)
        custom_holidays, custom_business = adjusted.get(key, (set(), set()))
        for value in custom_holidays:
            bespoke.addHoliday(ql.Date(value.day, value.month, value.year))
        for value in custom_business:
            qday = ql.Date(value.day, value.month, value.year)
            if base.isWeekend(qday.weekday()):
                raise UnsupportedInputError(
                    f"ORE calendar adjustment declares weekend business day {value} for {token}")
            bespoke.removeHoliday(qday)
        result.append(bespoke)
    if not result:
        raise UnsupportedInputError("ORE simulation calendar must contain at least one calendar")
    joint = result[0]
    for other in result[1:]:
        joint = ql.JointCalendar(joint, other, ql.JoinHolidays)
    return joint


def read_calendar_adjustments(path: Path | None, tokens: tuple[str, ...]):
    if path is None:
        return (), None
    raw = path.read_bytes()
    root = ET.fromstring(raw)
    if root.tag != "CalendarAdjustments":
        raise UnsupportedInputError("calendar adjustment source must use CalendarAdjustments root")
    selected = {token.upper() for token in tokens}
    values = []
    seen = set()
    for node in root.findall("./Calendar"):
        name = (node.get("name") or "").strip().upper()
        if not name or name in seen:
            raise UnsupportedInputError("calendar adjustment names must be nonempty and unique")
        seen.add(name)
        if name not in selected:
            continue

        def dates(section):
            holder = node.find(f"./{section}")
            if holder is None:
                raise UnsupportedInputError(f"calendar adjustment {name} is missing {section}")
            result = tuple(parse_source_date((item.text or "").strip(), f"calendar adjustment {name}")
                           for item in holder.findall("./Date"))
            if len(result) != len(set(result)):
                raise UnsupportedInputError(f"calendar adjustment {name}/{section} has duplicate dates")
            return result

        holidays = dates("AdditionalHolidays")
        business = dates("AdditionalBusinessDays")
        if set(holidays) & set(business):
            raise UnsupportedInputError(f"calendar adjustment {name} marks a date both holiday and business")
        values.append((name, holidays, business))
    return tuple(values), raw


__all__ = ["parse_source_date", "read_calendar_adjustments", "resolve_process_calendar"]
