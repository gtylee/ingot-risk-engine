"""Shared ORE aliases for simple non-regional QuantLib calendars."""
from __future__ import annotations

import QuantLib as ql


def resolve_simple_calendar(name: str) -> ql.Calendar | None:
    """Resolve explicit weekend-only or all-days-business calendar tokens.

    ORE's ``ored/utilities/calendarparser.cpp`` maps WeekendsOnly and
    UNMAPPED to the Saturday/Sunday holiday calendar, and NullCalendar to
    no holidays. Keep these economically
    distinct; callers retain ownership of missing-calendar defaults and
    their supported regional calendar subsets.
    """
    key = name.strip().upper().replace(" ", "")
    if key in {"WEEKENDSONLY", "WEEKENDS", "UNMAPPED"}:
        return ql.WeekendsOnly()
    if key in {"NULL", "NULLCALENDAR"}:
        return ql.NullCalendar()
    return None


__all__ = ["resolve_simple_calendar"]
