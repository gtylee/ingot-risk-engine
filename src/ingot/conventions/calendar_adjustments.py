"""Scoped ORE calendar adjustments with restoration of QuantLib's shared state."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import date
from threading import RLock
from typing import Iterator

import QuantLib as ql

from ingot.conventions.calendars import resolve_calendar

CalendarAdjustment = tuple[str, tuple[str, ...], tuple[str, ...]]
_ADJUSTMENT_LOCK = RLock()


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


__all__ = ["CalendarAdjustment", "applied_calendar_adjustments"]
