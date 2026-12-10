"""Scoped ORE calendar adjustments with restoration of QuantLib's shared state."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import date
from pathlib import Path
from threading import RLock
from typing import Iterator
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.conventions.calendars import resolve_calendar

CalendarAdjustment = tuple[str, tuple[str, ...], tuple[str, ...]]
_ADJUSTMENT_LOCK = RLock()


def read_calendar_adjustments(path: Path) -> tuple[CalendarAdjustment, ...]:
    """Read the standard ORE CalendarAdjustments file for existing calendars."""
    root = ET.parse(path).getroot()
    if root.tag != "CalendarAdjustments" or root.attrib:
        raise ValueError("calendar adjustment file requires a CalendarAdjustments root")
    combined: dict[str, tuple[set[str], set[str]]] = {}
    seen = set()
    for node in root:
        if node.tag != "Calendar" or set(node.attrib) != {"name"}:
            raise ValueError("unsupported calendar adjustment declaration")
        name = node.get("name", "").strip()
        if not name or name in seen:
            raise ValueError("calendar adjustment names must be unique and nonempty")
        seen.add(name)
        if node.find("BaseCalendar") is not None:
            raise ValueError("new BaseCalendar declarations are outside the supported calendar set")
        if set(child.tag for child in node) - {"AdditionalHolidays", "AdditionalBusinessDays"}:
            raise ValueError("unsupported calendar adjustment field")
        holidays = node.find("AdditionalHolidays")
        business = node.find("AdditionalBusinessDays")
        if holidays is None or business is None or holidays.attrib or business.attrib:
            raise ValueError("calendar adjustment requires holiday and business-day lists")
        if any(child.tag != "Date" or child.attrib or list(child) for child in (*holidays, *business)):
            raise ValueError("unsupported calendar adjustment date entry")
        holiday_days = tuple(sorted(date.fromisoformat((child.text or "").strip()).isoformat()
                                    for child in holidays))
        business_days = tuple(sorted(date.fromisoformat((child.text or "").strip()).isoformat()
                                     for child in business))
        if (len(set(holiday_days)) != len(holiday_days)
                or len(set(business_days)) != len(business_days)
                or set(holiday_days) & set(business_days)):
            raise ValueError("calendar adjustment dates must be unique and nonconflicting")
        calendar = resolve_calendar(name)
        if calendar is None or len(name.replace("(", ",").replace(")", ",").split(",")) != 1:
            raise ValueError(f"unsupported calendar adjustment calendar {name!r}")
        canonical = calendar.name()
        if canonical not in combined:
            combined[canonical] = (name, set(), set())
        _, old_holidays, old_business = combined[canonical]
        if (old_holidays & (set(holiday_days) | set(business_days))
                or old_business & (set(holiday_days) | set(business_days))
                or set(holiday_days) & old_business
                or set(business_days) & old_holidays):
            raise ValueError("calendar adjustment dates must be unique across aliases")
        old_holidays.update(holiday_days)
        old_business.update(business_days)
    return tuple((name, tuple(sorted(holidays)), tuple(sorted(business)))
                 for name, holidays, business in sorted(combined.values()))


@contextmanager
def applied_calendar_adjustments(
    adjustments: tuple[CalendarAdjustment, ...],
) -> Iterator[None]:
    """Apply ORE addHoliday/removeHoliday behavior and restore prior shared status."""
    with _ADJUSTMENT_LOCK:
        previous: list[tuple[ql.Calendar, ql.Date, bool]] = []
        try:
            for name, holidays, business_days in adjustments:
                calendar = resolve_calendar(name)
                if calendar is None:
                    raise ValueError(f"unsupported calendar adjustment calendar {name!r}")
                for day in holidays:
                    parsed = date.fromisoformat(day)
                    qday = ql.Date(parsed.day, parsed.month, parsed.year)
                    previous.append((calendar, qday, calendar.isBusinessDay(qday)))
                    calendar.addHoliday(qday)
                for day in business_days:
                    parsed = date.fromisoformat(day)
                    qday = ql.Date(parsed.day, parsed.month, parsed.year)
                    previous.append((calendar, qday, calendar.isBusinessDay(qday)))
                    calendar.removeHoliday(qday)
            yield
        finally:
            for calendar, day, was_business in reversed(previous):
                if was_business:
                    calendar.removeHoliday(day)
                else:
                    calendar.addHoliday(day)


__all__ = ["CalendarAdjustment", "read_calendar_adjustments", "applied_calendar_adjustments"]
