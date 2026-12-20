"""Scoped ORE calendar adjustments with restoration of QuantLib's shared state."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date
from threading import RLock
from typing import Callable, Iterator

import QuantLib as ql

from ingot.conventions.calendars import resolve_calendar

CalendarAdjustment = tuple[str, tuple[str, ...], tuple[str, ...]]
_ADJUSTMENT_LOCK = RLock()
_ISOLATED_CLI_WORKER: ContextVar[bool] = ContextVar(
    "ingot_isolated_calendar_adjustment_worker", default=False)


class EffectiveCalendarAdjustment(ValueError):
    """An otherwise valid directive changes a pristine calendar."""


def _in_isolated_cli_calendar_worker() -> bool:
    return _ISOLATED_CLI_WORKER.get()


@contextmanager
def _isolated_cli_calendar_worker() -> Iterator[None]:
    """Permit global QuantLib overrides only inside the private CLI child."""
    token = _ISOLATED_CLI_WORKER.set(True)
    try:
        yield
    finally:
        _ISOLATED_CLI_WORKER.reset(token)


def require_inert_calendar_adjustments(
    adjustments: tuple[CalendarAdjustment, ...],
    *, calendar_resolver: Callable[[str], ql.Calendar | None] = resolve_calendar,
) -> None:
    """Prove directives are no-ops without mutating shared calendars."""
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
                            raise EffectiveCalendarAdjustment(
                                f"effective calendarAdjustment on {name!r}: {value} as {mode} "
                                "requires isolated ordinary CLI execution")
                if calendar.addedHolidays() or calendar.removedHolidays():
                    raise ValueError(f"calendarAdjustment cannot prove pristine calendar {name!r}")
            except (AttributeError, RuntimeError) as exc:
                raise ValueError(f"calendarAdjustment cannot inspect pristine calendar {name!r}") from exc


def require_pristine_calendar_adjustment_scope(
    adjustments: tuple[CalendarAdjustment, ...],
    *, calendar_resolver: Callable[[str], ql.Calendar | None] = resolve_calendar,
) -> None:
    """Reject preexisting mutable overrides before an isolated native run."""
    with _ADJUSTMENT_LOCK:
        for name, holidays, business_days in adjustments:
            if not (holidays or business_days):
                continue
            calendar = calendar_resolver(name)
            try:
                if calendar is None or calendar.addedHolidays() or calendar.removedHolidays():
                    raise ValueError(f"calendarAdjustment cannot prove pristine calendar {name!r}")
            except (AttributeError, RuntimeError) as exc:
                raise ValueError(
                    f"calendarAdjustment cannot inspect pristine calendar {name!r}") from exc


@contextmanager
def applied_calendar_adjustments(
    adjustments: tuple[CalendarAdjustment, ...],
    *, calendar_resolver: Callable[[str], ql.Calendar | None] = resolve_calendar,
    require_pristine: bool = False,
) -> Iterator[None]:
    """Apply ORE addHoliday/removeHoliday in the private CLI child only.

    In-process callers may use directives proved to be no-ops; effective
    changes must run in a process isolated from unrelated QuantLib readers.
    """
    has_dates = any(holidays or business_days for _, holidays, business_days in adjustments)
    if has_dates and not _ISOLATED_CLI_WORKER.get():
        try:
            require_inert_calendar_adjustments(
                adjustments, calendar_resolver=calendar_resolver)
        except EffectiveCalendarAdjustment as exc:
            raise ValueError(
                "effective calendarAdjustment requires the isolated ordinary CLI; "
                "in-process QuantLib calendar mutation is unsupported") from exc
        yield
        return

    with _ADJUSTMENT_LOCK:
        if require_pristine:
            require_pristine_calendar_adjustment_scope(
                adjustments, calendar_resolver=calendar_resolver)
        previous: list[tuple[ql.Calendar, ql.Date, bool]] = []
        try:
            for name, holidays, business_days in adjustments:
                calendar = calendar_resolver(name)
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


__all__ = [
    "CalendarAdjustment", "applied_calendar_adjustments",
    "require_inert_calendar_adjustments", "require_pristine_calendar_adjustment_scope",
]
