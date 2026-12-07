"""Bounded ORE day-counter names with QuantLib year fractions."""
from __future__ import annotations

from datetime import date, datetime

import QuantLib as ql


def _date(value: date) -> ql.Date:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise ValueError("expected a calendar date")
    return ql.Date(value.day, value.month, value.year)


def day_counter(name: str) -> ql.DayCounter:
    if not isinstance(name, str):
        raise ValueError("day count must be a string")
    key = name.strip().upper().replace(" ", "")
    if key in {"A360", "ACT/360", "ACTUAL/360"}:
        return ql.Actual360()
    if key in {"A365F", "A365", "ACT/365F", "ACT/365", "ACTUAL/365(FIXED)"}:
        return ql.Actual365Fixed()
    if key in {"30/360", "30U/360", "T360"}:
        return ql.Thirty360(ql.Thirty360.USA)
    if key in {"30E/360", "30E/360(EUROBOND BASIS)"}:
        return ql.Thirty360(ql.Thirty360.European)
    # Pinned ORE parsers.cpp maps the unqualified ACT/ACT spelling to ISDA.
    if key in {"ACT/ACT", "ACT/ACT.ISDA", "ACT/ACT(ISDA)", "ACTUAL/ACTUAL(ISDA)"}:
        return ql.ActualActual(ql.ActualActual.ISDA)
    raise ValueError(f"unsupported day count {name!r}")


def year_fraction(name: str, start: date, end: date) -> float:
    if end <= start:
        raise ValueError("accrual end must follow start")
    return float(day_counter(name).yearFraction(_date(start), _date(end)))


__all__ = ["day_counter", "year_fraction"]
