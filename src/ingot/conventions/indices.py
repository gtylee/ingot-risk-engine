"""Exact IBOR dates from the supported QuantLib index conventions."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime

import QuantLib as ql


def _date(value: date) -> ql.Date:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise ValueError("expected a calendar date")
    return ql.Date(value.day, value.month, value.year)


def _python_date(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


_SUPPORTED = {"EUR-EURIBOR-3M": ("EUR", "3M"), "EUR-EURIBOR-6M": ("EUR", "6M"),
              "GBP-LIBOR-3M": ("GBP", "3M"), "GBP-LIBOR-6M": ("GBP", "6M")}


def _index(name: str) -> ql.IborIndex:
    key = name.strip().upper()
    if key not in _SUPPORTED:
        raise ValueError(f"unsupported index {name!r}; supported EUR-EURIBOR and GBP-LIBOR 3M/6M only")
    if key == "EUR-EURIBOR-3M":
        return ql.Euribor3M()
    if key == "EUR-EURIBOR-6M":
        return ql.Euribor6M()
    return ql.GBPLibor(ql.Period(_SUPPORTED[key][1]))


@dataclass(frozen=True, slots=True)
class IndexConvention:
    name: str
    currency: str
    tenor: str
    fixing_days: int
    fixing_calendar: str
    day_count: str


@dataclass(frozen=True, slots=True)
class IndexDates:
    convention: IndexConvention
    fixing_date: date
    value_date: date
    maturity_date: date
    index_accrual: float


def resolve_index(name: str, *, tenor: str | None = None) -> IndexConvention:
    """Resolve one named index; a supplied tenor must match the index name."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("index name must be non-empty")
    key = name.strip().upper()
    index = _index(key)
    currency, canonical_tenor = _SUPPORTED[key]
    if tenor is not None and tenor.strip().upper() != canonical_tenor:
        raise ValueError(f"index tenor mismatch: {key} requires {canonical_tenor}, got {tenor!r}")
    return IndexConvention(key, currency, canonical_tenor, index.fixingDays(),
                           index.fixingCalendar().name(), index.dayCounter().name())


def resolve_index_dates(name: str, fixing_date: date, *, tenor: str | None = None) -> IndexDates:
    """Resolve the index's own fixing, value, maturity and accrual dates."""
    convention = resolve_index(name, tenor=tenor)
    index = _index(convention.name)
    fixing = _date(fixing_date)
    if not index.isValidFixingDate(fixing):
        raise ValueError(f"{fixing_date} is not a valid {convention.name} fixing date")
    value = index.valueDate(fixing)
    maturity = index.maturityDate(value)
    accrual = float(index.dayCounter().yearFraction(value, maturity))
    if accrual <= 0:
        raise ValueError("index accrual must be positive")
    return IndexDates(convention, fixing_date, _python_date(value),
                      _python_date(maturity), accrual)


__all__ = ["IndexConvention", "IndexDates", "resolve_index", "resolve_index_dates"]
