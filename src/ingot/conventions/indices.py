"""Named QuantLib indexes and their source-facing conventions."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Callable

import QuantLib as ql


def _date(value: date) -> ql.Date:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise ValueError("expected a calendar date")
    return ql.Date(value.day, value.month, value.year)


def _python_date(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


IndexFactory = Callable[[ql.YieldTermStructureHandle], ql.IborIndex]


def _term_factory(family: str, tenor: str) -> IndexFactory:
    period = ql.Period(tenor)
    if family == "EUR-EURIBOR":
        return lambda handle: ql.Euribor(period, handle)
    if family == "GBP-LIBOR":
        return lambda handle: ql.GBPLibor(period, handle)
    if family == "USD-LIBOR":
        return lambda handle: ql.USDLibor(period, handle)
    raise AssertionError(f"unregistered index family {family!r}")


_TERM_TENORS = {
    "EUR-EURIBOR": frozenset({"1M", "3M", "6M", "12M"}),
    "GBP-LIBOR": frozenset({"1M", "3M", "6M", "12M"}),
    "USD-LIBOR": frozenset({"1M", "3M", "6M", "12M"}),
}
_OVERNIGHT_FACTORIES: dict[str, IndexFactory] = {
    "EUR-EONIA": lambda handle: ql.Eonia(handle),
    "EUR-ESTER": lambda handle: ql.Estr(handle),
    "EUR-ESTR": lambda handle: ql.Estr(handle),
    "GBP-SONIA": lambda handle: ql.Sonia(handle),
    "USD-SOFR": lambda handle: ql.Sofr(handle),
    "USD-FEDFUNDS": lambda handle: ql.FedFunds(handle),
}


def _canonical_name(name: str, tenor: str | None = None) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("index name must be non-empty")
    key = name.strip().upper()
    if key in _TERM_TENORS:
        if tenor is None or not isinstance(tenor, str) or not tenor.strip():
            raise ValueError(f"term tenor is required for index family {key}")
        key = f"{key}-{tenor.strip().upper()}"
    elif tenor is not None:
        if not isinstance(tenor, str) or not tenor.strip():
            raise ValueError("index tenor must be non-empty")
        supplied = tenor.strip().upper()
        if key in _OVERNIGHT_FACTORIES:
            raise ValueError(f"overnight index {key} does not accept a tenor")
        if not key.endswith(f"-{supplied}"):
            raise ValueError(f"index tenor mismatch: {key} does not match {supplied}")

    family, separator, period = key.rpartition("-")
    if separator and family in _TERM_TENORS:
        if period not in _TERM_TENORS[family]:
            raise ValueError(f"unsupported index tenor {period!r} for {family}")
        return key
    if key in _OVERNIGHT_FACTORIES:
        return key
    raise ValueError(f"unsupported index {name!r}")


def make_index(name: str, *, tenor: str | None = None,
               forwarding_curve: ql.YieldTermStructure | ql.YieldTermStructureHandle | None = None
               ) -> ql.IborIndex:
    """Construct one explicitly supported ORE-named index.

    Term indexes and overnight indexes share this factory so curve helpers,
    fixing projection and contract compilation use the same QuantLib source
    conventions. A bare family name is accepted only with an explicit tenor.
    """
    key = _canonical_name(name, tenor)
    handle = (forwarding_curve if isinstance(forwarding_curve, ql.YieldTermStructureHandle)
              else ql.YieldTermStructureHandle(forwarding_curve)
              if forwarding_curve is not None else ql.YieldTermStructureHandle())
    if key in _OVERNIGHT_FACTORIES:
        return _OVERNIGHT_FACTORIES[key](handle)
    family, _, period = key.rpartition("-")
    return _term_factory(family, period)(handle)


def make_overnight_index(name: str, *, tenor: str | None = None,
                         forwarding_curve: ql.YieldTermStructure | ql.YieldTermStructureHandle | None = None
                         ) -> ql.OvernightIndex:
    """Construct a registered overnight index, rejecting term indexes."""
    key = _canonical_name(name, tenor)
    if key not in _OVERNIGHT_FACTORIES:
        raise ValueError(f"index {key!r} is not overnight")
    return make_index(key, forwarding_curve=forwarding_curve)


@dataclass(frozen=True, slots=True)
class IndexConvention:
    name: str
    currency: str
    tenor: str | None
    fixing_days: int
    fixing_calendar: str
    day_count: str
    overnight: bool = False


@dataclass(frozen=True, slots=True)
class IndexDates:
    convention: IndexConvention
    fixing_date: date
    value_date: date
    maturity_date: date
    index_accrual: float


def resolve_index(name: str, *, tenor: str | None = None) -> IndexConvention:
    """Resolve a supported name to the conventions of its QuantLib index."""
    key = _canonical_name(name, tenor)
    index = make_index(key)
    family, separator, period = key.rpartition("-")
    is_overnight = not (separator and family in _TERM_TENORS)
    return IndexConvention(
        key,
        index.currency().code().upper(),
        None if is_overnight else period,
        int(index.fixingDays()),
        index.fixingCalendar().name(),
        index.dayCounter().name(),
        is_overnight,
    )


def resolve_index_dates(name: str, fixing_date: date, *, tenor: str | None = None) -> IndexDates:
    """Resolve a term index's fixing, value, maturity and accrual dates."""
    convention = resolve_index(name, tenor=tenor)
    if convention.overnight:
        raise ValueError(f"overnight index {convention.name} has no term maturity")
    index = make_index(convention.name)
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


__all__ = ["IndexConvention", "IndexDates", "make_index", "make_overnight_index",
           "resolve_index", "resolve_index_dates"]
