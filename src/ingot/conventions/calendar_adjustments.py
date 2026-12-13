"""Scoped ORE calendar adjustments with restoration of QuantLib's shared state."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import date
from threading import RLock
from typing import Callable, Iterator

import QuantLib as ql

from ingot.conventions.calendars import resolve_calendar

CalendarAdjustment = tuple[str, tuple[str, ...], tuple[str, ...]]
_ADJUSTMENT_LOCK = RLock()


def require_inert_calendar_adjustments(
    adjustments: tuple[CalendarAdjustment, ...],
    *, calendar_resolver: Callable[[str], ql.Calendar | None] = resolve_calendar,
) -> None:
    """Prove primitive changes are no-ops without applying them.

    A shared calendar with any existing override is not a pristine baseline.
    Serialize against other INGOT calendar writers, and fail if this runtime
    cannot inspect the override state.
    """
    with _ADJUSTMENT_LOCK:
        for name, holidays, business_days in adjustments:
            if not (holidays or business_days):
                continue
            calendar = calendar_resolver(name)
            try:
                if calendar is None or calendar.addedHolidays() or calendar.removedHolidays():
                    raise ValueError(f"calendarAdjustment cannot prove pristine calendar {name!r}")
                for values, must_be_business in ((holidays, False), (business_days, True)):
                    for value in values:
                        day = ql.Date.from_date(date.fromisoformat(value))
                        if bool(calendar.isBusinessDay(day)) != must_be_business:
                            mode = "holiday" if not must_be_business else "business day"
                            raise ValueError(
                                f"effective calendarAdjustment on {name!r}: {value} as {mode} "
                                "is unsupported for Exposure financial reports")
                if calendar.addedHolidays() or calendar.removedHolidays():
                    raise ValueError(f"calendarAdjustment cannot prove pristine calendar {name!r}")
            except (AttributeError, RuntimeError) as exc:
                raise ValueError(f"calendarAdjustment cannot inspect pristine calendar {name!r}") from exc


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


__all__ = ["CalendarAdjustment", "applied_calendar_adjustments", "require_inert_calendar_adjustments"]
