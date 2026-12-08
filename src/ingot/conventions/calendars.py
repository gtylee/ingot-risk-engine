"""Shared bounded ORE calendar aliases backed by QuantLib holiday calendars."""
from __future__ import annotations

import QuantLib as ql


def resolve_simple_calendar(name: str) -> ql.Calendar | None:
    """Resolve explicit weekend-only or all-days-business calendar tokens.

    ORE's ``ored/utilities/calendarparser.cpp`` maps WeekendsOnly and
    UNMAPPED to the Saturday/Sunday holiday calendar, and NullCalendar to
    no holidays. Keep these economically
    distinct; callers retain ownership of missing-calendar defaults and
    their supported source-calendar coverage.
    """
    key = name.strip().upper().replace(" ", "")
    if key in {"WEEKENDSONLY", "WEEKENDS", "UNMAPPED"}:
        return ql.WeekendsOnly()
    if key in {"NULL", "NULLCALENDAR"}:
        return ql.NullCalendar()
    return None


def _named_calendar(name: str) -> ql.Calendar | None:
    """Recognise source names already supported by INGOT's schedule layer.

    Pinned ORE CalendarParser supplies these named aliases. They are not
    inferred from the trade currency: only an explicitly selected token is
    resolved here.
    """
    table = {
        "TARGET": ql.TARGET, "TGT": ql.TARGET, "EUTA": ql.TARGET, "EUR": ql.TARGET,
        "UK": ql.UnitedKingdom, "GBLO": ql.UnitedKingdom,
        "GBP": ql.UnitedKingdom, "UNITEDKINGDOM": ql.UnitedKingdom,
        "US": lambda: ql.UnitedStates(ql.UnitedStates.Settlement),
        "USNY": lambda: ql.UnitedStates(ql.UnitedStates.Settlement),
        "US-SET": lambda: ql.UnitedStates(ql.UnitedStates.Settlement),
        "UNITEDSTATES": lambda: ql.UnitedStates(ql.UnitedStates.Settlement),
        "US-FED": lambda: ql.UnitedStates(ql.UnitedStates.FederalReserve),
        "US-GOV": lambda: ql.UnitedStates(ql.UnitedStates.GovernmentBond),
        "US-SOFR": lambda: ql.UnitedStates(ql.UnitedStates.SOFR),
        "CHF": ql.Switzerland, "ZUB": ql.Switzerland,
        "JPY": ql.Japan, "JP": ql.Japan, "JAPAN": ql.Japan,
        "JPTO": ql.Japan, "JPN": ql.Japan,
        "RUB": ql.Russia, "SS": ql.Sweden, "SEK": ql.Sweden,
        "ZAR": ql.SouthAfrica,
    }
    key = name.strip().upper().replace(" ", "")
    if key in table:
        return table[key]()
    return resolve_simple_calendar(name)


def resolve_calendar(name: str) -> ql.Calendar | None:
    """Resolve a bounded explicit named or joined ORE calendar.

    ORE's CalendarParser discards the joint-rule name and constructs a
    QuantLib JointCalendar with the default JoinHolidays, even when the
    input says JoinBusinessDays. Unknown tokens return None, allowing
    callers to preserve their own contextual error and missing defaults.
    This is not an implementation of native amended/custom calendars.
    """
    if not isinstance(name, str) or not name.strip():
        return None
    named = _named_calendar(name)
    if named is not None:
        return named
    key = name.strip().upper()
    parts = key.replace("(", ",").replace(")", ",").split(",")
    names = [part.strip() for part in parts if part.strip() and
             part.strip() not in {"JOINHOLIDAYS", "JOINBUSINESSDAYS"}]
    if len(names) < 2:
        return None
    calendars = [_named_calendar(part) for part in names]
    if any(calendar is None for calendar in calendars):
        return None
    return ql.JointCalendar(calendars, ql.JoinHolidays)


__all__ = ["resolve_calendar", "resolve_simple_calendar"]
