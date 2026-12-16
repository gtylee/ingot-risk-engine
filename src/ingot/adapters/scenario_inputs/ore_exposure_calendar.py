"""Resolve the ORE Exposure process calendar and source adjustments."""
from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.exposure_calendar_guard import exposure_calendar_source
from ingot.adapters.ore_calendar_adjustments import parse_calendar_adjustments
from ingot.errors import UnsupportedInputError
from ingot.conventions.calendars import resolve_calendar, calendar_tokens
from ingot.conventions.ore_calendar_aliases import resolve_exact_ore_primitive_calendar


def parse_source_date(value: str, label: str) -> date:
    try:
        if len(value) == 8 and value.isdigit():
            return datetime.strptime(value, "%Y%m%d").date()
        return date.fromisoformat(value)
    except ValueError as exc:
        raise UnsupportedInputError(f"invalid ORE {label} date {value!r}") from exc


def resolve_process_calendar(tokens: tuple[str, ...], asof: date, grid_input, adjustments):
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
    start = q_asof - ql.Period(1, ql.Years) if q_asof.year() > 1901 else q_asof
    adjusted = {}
    for name, holidays, business in adjustments:
        source_calendar = resolve_calendar(name)
        if source_calendar is None:
            raise UnsupportedInputError(f"unsupported source calendar adjustment {name!r}")
        existing_holidays, existing_business = adjusted.setdefault(source_calendar.name(), (set(), set()))
        existing_holidays.update(holidays)
        existing_business.update(business)
        if existing_holidays & existing_business:
            raise UnsupportedInputError(f"conflicting adjustments for source calendar {name!r}")
    result = []
    for token in calendar_tokens(",".join(tokens)):
        key = token.strip().upper()
        base = resolve_calendar(key)
        if base is None:
            raise UnsupportedInputError(f"ORE simulation calendar {token!r} is outside the supported source scope")
        bespoke = ql.BespokeCalendar(token)
        # Copy the selected source calendar's actual weekend policy; not
        # every configured country uses Saturday/Sunday (and Null uses none).
        for weekday in (ql.Monday, ql.Tuesday, ql.Wednesday, ql.Thursday,
                        ql.Friday, ql.Saturday, ql.Sunday):
            if base.isWeekend(weekday):
                bespoke.addWeekend(weekday)
        for ordinal in range(start.serialNumber(), end.serialNumber() + 1):
            day = ql.Date(ordinal)
            if base.isHoliday(day) and not base.isWeekend(day.weekday()):
                bespoke.addHoliday(day)
            elif base.isBusinessDay(day) and base.isWeekend(day.weekday()):
                bespoke.removeHoliday(day)
        custom_holidays, custom_business = adjusted.get(base.name(), (set(), set()))
        for value in custom_holidays:
            bespoke.addHoliday(ql.Date(value.day, value.month, value.year))
        for value in custom_business:
            qday = ql.Date(value.day, value.month, value.year)
            bespoke.removeHoliday(qday)
        result.append(bespoke)
    if not result:
        raise UnsupportedInputError("ORE simulation calendar must contain at least one calendar")
    joint = result[0]
    for other in result[1:]:
        joint = ql.JointCalendar(joint, other, ql.JoinHolidays)
    return joint


def read_calendar_adjustments(path: Path | None, tokens: tuple[str, ...], *,
                              entrypoint: Path | None = None):
    raw, exact_source = exposure_calendar_source(path, entrypoint=entrypoint)
    if raw is None:
        return (), raw
    selected = {calendar.name() for token in calendar_tokens(",".join(tokens))
                if (calendar := resolve_calendar(token)) is not None}
    if exact_source:
        rows = parse_calendar_adjustments(
            raw, strict_iso_dates=True, exact_native_names=True)
        values = []
        for name, holidays, business in rows:
            calendar = resolve_exact_ore_primitive_calendar(name)
            if calendar is not None and calendar.name() in selected:
                values.append((name,
                               tuple(date.fromisoformat(value) for value in holidays),
                               tuple(date.fromisoformat(value) for value in business)))
        return tuple(values), raw
    root = ET.fromstring(raw)
    if root.tag != "CalendarAdjustments":
        raise UnsupportedInputError("calendar adjustment source must use CalendarAdjustments root")
    values = []
    seen = set()
    for node in root.findall("./Calendar"):
        name = (node.get("name") or "").strip().upper()
        if not name or name in seen:
            raise UnsupportedInputError("calendar adjustment names must be nonempty and unique")
        seen.add(name)
        calendar = resolve_calendar(name)
        if calendar is None or calendar.name() not in selected:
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
