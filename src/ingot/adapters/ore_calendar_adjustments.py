"""Parse source ORE calendar adjustments into core adjustment values."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.conventions.calendar_adjustments import CalendarAdjustment
from ingot.conventions.calendars import resolve_calendar
from ingot.conventions.ore_calendar_aliases import resolve_exact_ore_primitive_calendar


def read_calendar_adjustments(path: Path) -> tuple[CalendarAdjustment, ...]:
    """Read supported ORE CalendarAdjustments from an input file."""
    return parse_calendar_adjustments(path.read_bytes())


def parse_calendar_adjustments(
    raw: bytes, *, strict_iso_dates: bool = False, exact_native_names: bool = False,
) -> tuple[CalendarAdjustment, ...]:
    """Parse already-bound adjustment bytes without changing any calendar."""
    root = ET.fromstring(raw)
    if root.tag != "CalendarAdjustments" or root.attrib or (root.text or "").strip():
        raise ValueError("calendar adjustment file requires a CalendarAdjustments root")
    combined: dict[str, tuple[set[str], set[str]]] = {}
    seen = set()
    for node in root:
        if (node.tag != "Calendar" or set(node.attrib) != {"name"}
                or (node.text or "").strip() or (node.tail or "").strip()):
            raise ValueError("unsupported calendar adjustment declaration")
        name = node.get("name", "")
        if not exact_native_names:
            name = name.strip()
        if not name or name in seen:
            raise ValueError("calendar adjustment names must be unique and nonempty")
        seen.add(name)
        if node.find("BaseCalendar") is not None:
            raise ValueError("new BaseCalendar declarations are outside the supported calendar set")
        if (len(node) != 2 or {child.tag for child in node} !=
                {"AdditionalHolidays", "AdditionalBusinessDays"}):
            raise ValueError("unsupported calendar adjustment field")
        holidays = node.find("AdditionalHolidays")
        business = node.find("AdditionalBusinessDays")
        if (holidays is None or business is None
                or any(holder.attrib or (holder.text or "").strip() or (holder.tail or "").strip()
                       for holder in (holidays, business))):
            raise ValueError("calendar adjustment requires holiday and business-day lists")
        if any(child.tag != "Date" or child.attrib or len(child) or (child.tail or "").strip()
               for child in (*holidays, *business)):
            raise ValueError("unsupported calendar adjustment date entry")
        def dates(holder: ET.Element) -> tuple[str, ...]:
            raw_days = tuple((child.text or "").strip() for child in holder)
            parsed = tuple(date.fromisoformat(value).isoformat() for value in raw_days)
            if strict_iso_dates and raw_days != parsed:
                raise ValueError("calendar adjustment dates must use YYYY-MM-DD")
            return tuple(sorted(parsed))

        holiday_days, business_days = dates(holidays), dates(business)
        if (len(set(holiday_days)) != len(holiday_days)
                or len(set(business_days)) != len(business_days)
                or set(holiday_days) & set(business_days)):
            raise ValueError("calendar adjustment dates must be unique and nonconflicting")
        if exact_native_names:
            calendar = resolve_exact_ore_primitive_calendar(name)
        else:
            calendar = resolve_calendar(name)
            if len(name.replace("(", ",").replace(")", ",").split(",")) != 1:
                calendar = None
        if calendar is None:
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


__all__ = ["parse_calendar_adjustments", "read_calendar_adjustments"]
