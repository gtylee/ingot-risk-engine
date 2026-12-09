"""Named QuantLib indexes and their source-facing conventions."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Callable

import QuantLib as ql

from ingot.conventions.calendars import resolve_simple_calendar


def _date(value: date) -> ql.Date:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise ValueError("expected a calendar date")
    return ql.Date(value.day, value.month, value.year)


def _python_date(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


IndexFactory = Callable[[ql.YieldTermStructureHandle], ql.IborIndex]


@dataclass(frozen=True, slots=True)
class IndexOverrideSpec:
    """Source-defined ORE IborIndex convention for one canonical index ID."""
    identifier: str
    fixing_calendar: str
    day_counter: str
    settlement_days: int
    business_day_convention: str
    end_of_month: bool

    def __post_init__(self) -> None:
        if not all(isinstance(value, str) and value.strip() for value in
                   (self.identifier, self.fixing_calendar, self.day_counter,
                    self.business_day_convention)):
            raise ValueError("index override fields must be non-empty strings")
        if (isinstance(self.settlement_days, bool) or not isinstance(self.settlement_days, int)
                or self.settlement_days < 0 or not isinstance(self.end_of_month, bool)):
            raise ValueError("invalid index override fixing days or end-of-month flag")
        object.__setattr__(self, "identifier", self.identifier.strip().upper())


def _term_factory(family: str, tenor: str) -> IndexFactory:
    period = ql.Period(tenor)
    if family == "EUR-EURIBOR":
        return lambda handle: ql.Euribor(period, handle)
    if family == "GBP-LIBOR":
        return lambda handle: ql.GBPLibor(period, handle)
    if family == "USD-LIBOR":
        return lambda handle: ql.USDLibor(period, handle)
    if family == "CHF-LIBOR":
        return lambda handle: ql.CHFLibor(period, handle)
    if family == "JPY-LIBOR":
        return lambda handle: ql.JPYLibor(period, handle)
    if family == "SEK-STIBOR":
        # QuantExt/qle/indexes/ibor/sekstibor.hpp defines this constructor.
        return lambda handle: ql.IborIndex(
            "SEK-STIBOR", period, 2, ql.SEKCurrency(), ql.Sweden(),
            ql.ModifiedFollowing, False, ql.Actual360(), handle,
        )
    if family == "RUB-MOSPRIME":
        # ORE's indexparser maps RUB-MOSPRIME to QuantLib::Mosprime.
        return lambda handle: ql.Mosprime(period, handle)
    raise AssertionError(f"unregistered index family {family!r}")


_TERM_TENORS = {
    "EUR-EURIBOR": frozenset({"1W", "1M", "2M", "3M", "4M", "5M", "6M",
                               "7M", "8M", "9M", "10M", "11M", "12M", "1Y"}),
    "GBP-LIBOR": frozenset({"1W", "2W", "1M", "2M", "3M", "6M", "9M", "12M"}),
    "USD-LIBOR": frozenset({"1W", "1M", "2M", "3M", "6M", "12M"}),
    "CHF-LIBOR": frozenset({"1W", "2W", "3W", "1M", "2M", "3M", "6M", "12M"}),
    "JPY-LIBOR": frozenset({"1W", "1M", "2M", "3M", "6M", "12M"}),
    "SEK-STIBOR": frozenset({"1W", "1M", "2M", "3M", "6M", "12M"}),
    "RUB-MOSPRIME": frozenset({"1W", "1M", "2M", "3M", "6M", "12M"}),
}
_OVERNIGHT_FACTORIES: dict[str, IndexFactory] = {
    "EUR-EONIA": lambda handle: ql.Eonia(handle),
    "EUR-ESTER": lambda handle: ql.Estr(handle),
    "EUR-ESTR": lambda handle: ql.Estr(handle),
    "GBP-SONIA": lambda handle: ql.Sonia(handle),
    "USD-SOFR": lambda handle: ql.Sofr(handle),
    "USD-FEDFUNDS": lambda handle: ql.FedFunds(handle),
    # QuantExt PrimeIndex: zero settlement, Federal Reserve calendar, ACT/360.
    "USD-PRIME": lambda handle: ql.OvernightIndex(
        "Prime", 0, ql.USDCurrency(), ql.UnitedStates(ql.UnitedStates.FederalReserve),
        ql.Actual360(), handle,
    ),
    # Pinned QuantExt CHFTois: one settlement day, Switzerland, Actual/360.
    "CHF-TOIS": lambda handle: ql.OvernightIndex(
        "CHF-TOIS", 1, ql.CHFCurrency(), ql.Switzerland(), ql.Actual360(), handle,
    ),
    # ORE's index parser maps JPY-TONAR to QuantLib::Tonar.
    "JPY-TONAR": lambda handle: ql.Tonar(handle),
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


def _override_calendar(name: str) -> ql.Calendar:
    calendars = []
    for raw in name.split(","):
        key = raw.strip().upper().replace(" ", "")
        simple = resolve_simple_calendar(raw)
        if simple is not None:
            calendars.append(simple)
        elif key == "TARGET":
            calendars.append(ql.TARGET())
        elif key in {"UK", "UNITEDKINGDOM"}:
            calendars.append(ql.UnitedKingdom())
        else:
            raise ValueError(f"unsupported index fixing calendar {raw.strip()!r}")
    if not calendars:
        raise ValueError("index fixing calendar must be non-empty")
    result = calendars[0]
    for calendar in calendars[1:]:
        result = ql.JointCalendar(result, calendar, ql.JoinHolidays)
    return result


def _override_day_counter(name: str) -> ql.DayCounter:
    key = name.strip().upper().replace(" ", "")
    if key in {"A360", "ACT/360", "ACTUAL/360"}:
        return ql.Actual360()
    if key in {"A365", "A365F", "ACT/365", "ACT/365F", "ACTUAL/365(FIXED)"}:
        return ql.Actual365Fixed()
    if key in {"30/360", "30U/360"}:
        return ql.Thirty360(ql.Thirty360.USA)
    raise ValueError(f"unsupported index day counter {name!r}")


def _override_bdc(name: str) -> int:
    table = {"F": ql.Following, "FOLLOWING": ql.Following,
             "MF": ql.ModifiedFollowing, "MODIFIEDFOLLOWING": ql.ModifiedFollowing,
             "P": ql.Preceding, "PRECEDING": ql.Preceding,
             "U": ql.Unadjusted, "UNADJUSTED": ql.Unadjusted}
    try:
        return table[name.strip().upper()]
    except KeyError as exc:
        raise ValueError(f"unsupported index business-day convention {name!r}") from exc


def _effective_index(key: str, handle: ql.YieldTermStructureHandle,
                     override: IndexOverrideSpec | None) -> ql.IborIndex:
    if override is None:
        if key in _OVERNIGHT_FACTORIES:
            return _OVERNIGHT_FACTORIES[key](handle)
        family, _, period = key.rpartition("-")
        return _term_factory(family, period)(handle)
    if override.identifier != key:
        raise ValueError(f"index override {override.identifier!r} does not match {key!r}")
    if key in _OVERNIGHT_FACTORIES:
        raise ValueError("explicit overnight IborIndex overrides are unsupported")
    calendar = _override_calendar(override.fixing_calendar)
    day_counter = _override_day_counter(override.day_counter)
    base = _effective_index(key, handle, None)
    family, _, period = key.rpartition("-")
    return ql.IborIndex(family, ql.Period(period), override.settlement_days,
                        base.currency(), calendar, _override_bdc(override.business_day_convention),
                        override.end_of_month, day_counter, handle)


def make_index(name: str, *, tenor: str | None = None,
               forwarding_curve: ql.YieldTermStructure | ql.YieldTermStructureHandle | None = None,
               override: IndexOverrideSpec | None = None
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
    return _effective_index(key, handle, override)


def make_overnight_index(name: str, *, tenor: str | None = None,
                         forwarding_curve: ql.YieldTermStructure | ql.YieldTermStructureHandle | None = None,
                         override: IndexOverrideSpec | None = None
                         ) -> ql.OvernightIndex:
    """Construct a registered overnight index, rejecting term indexes."""
    key = _canonical_name(name, tenor)
    if key not in _OVERNIGHT_FACTORIES:
        raise ValueError(f"index {key!r} is not overnight")
    return make_index(key, forwarding_curve=forwarding_curve, override=override)


@dataclass(frozen=True, slots=True)
class IndexConvention:
    name: str
    currency: str
    tenor: str | None
    fixing_days: int
    fixing_calendar: str
    day_count: str
    overnight: bool = False
    business_day_convention: int = ql.ModifiedFollowing
    end_of_month: bool = False


@dataclass(frozen=True, slots=True)
class IndexDates:
    convention: IndexConvention
    fixing_date: date
    value_date: date
    maturity_date: date
    index_accrual: float


def resolve_index(name: str, *, tenor: str | None = None,
                  override: IndexOverrideSpec | None = None) -> IndexConvention:
    """Resolve a supported name to the conventions of its QuantLib index."""
    key = _canonical_name(name, tenor)
    index = make_index(key, override=override)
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
        index.businessDayConvention(), index.endOfMonth(),
    )


def resolve_index_dates(name: str, fixing_date: date, *, tenor: str | None = None,
                        override: IndexOverrideSpec | None = None) -> IndexDates:
    """Resolve a term index's fixing, value, maturity and accrual dates."""
    convention = resolve_index(name, tenor=tenor, override=override)
    if convention.overnight:
        raise ValueError(f"overnight index {convention.name} has no term maturity")
    index = make_index(convention.name, override=override)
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


__all__ = ["IndexConvention", "IndexDates", "IndexOverrideSpec", "make_index", "make_overnight_index",
           "resolve_index", "resolve_index_dates"]
