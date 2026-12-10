"""Parse source ORE calendar adjustments into core adjustment values."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.conventions.calendar_adjustments import CalendarAdjustment
from ingot.conventions.calendars import resolve_calendar


def read_calendar_adjustments(path: Path) -> tuple[CalendarAdjustment, ...]:
    """Read supported ORE CalendarAdjustments from an input file."""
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


__all__ = ["read_calendar_adjustments"]
