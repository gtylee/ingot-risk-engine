"""Named QuantLib indexes and their source-facing conventions."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from hashlib import sha256
from typing import Callable, Mapping

import QuantLib as ql

from ingot.conventions.calendars import resolve_calendar
from ingot.conventions.daycounts import day_counter
from ingot.conventions.index_identity import (index_period, canonical_index_tenor,
                                               canonical_index_declaration_id, literal_index_tenor)


def _date(value: date) -> ql.Date:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise ValueError("expected a calendar date")
    return ql.Date(value.day, value.month, value.year)


def _python_date(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


IndexFactory = Callable[[ql.YieldTermStructureHandle], ql.IborIndex]


def _explicit_currency(code: str) -> ql.Currency:
    # ORE parseCurrency uses an explicit currency registry. QuantLib's
    # exported XXXCurrency classes are the equivalent proven subset;
    # never create a guessed country/currency convention for an unknown ID.
    if len(code) != 3 or not code.isascii() or not code.isalpha():
        raise ValueError("index currency must be an explicit three-letter code")
    factory = getattr(ql, f"{code}Currency", None)
    if factory is None:
        raise ValueError(f"unsupported configured index currency {code!r}")
    currency = factory()
    if not isinstance(currency, ql.Currency) or currency.code().upper() != code:
        raise ValueError(f"QuantLib currency identity differs from configured {code!r}")
    return currency


@dataclass(frozen=True, slots=True)
class IndexOverrideSpec:
    """Explicit ORE IborIndex or OvernightIndex declaration.

    A term declaration carries all six source fields; an overnight declaration
    has no tenor, roll convention or EOM flag. The source ID, not a guessed
    default family, supplies the currency and tenor.
    """
    identifier: str
    fixing_calendar: str
    day_counter: str
    settlement_days: int
    business_day_convention: str | None = None
    end_of_month: bool | None = None
    overnight: bool = field(default=False, repr=False)

    def __post_init__(self) -> None:
        if not all(isinstance(value, str) and value.strip() for value in
                   (self.identifier, self.fixing_calendar, self.day_counter)):
            raise ValueError("index override fields must be non-empty strings")
        if (type(self.settlement_days) is not int or self.settlement_days < 0
                or type(self.overnight) is not bool):
            raise ValueError("invalid index override fixing days or type")
        identifier = self.identifier.strip().upper()
        tokens = identifier.split("-")
        if (len(tokens) != (2 if self.overnight else 3)
                or any(not part for part in tokens)):
            raise ValueError("index override ID must be CCY-INDEX or CCY-INDEX-TERM")
        _explicit_currency(tokens[0])
        if self.overnight:
            if self.business_day_convention is not None or self.end_of_month is not None:
                raise ValueError("overnight declaration has no term roll/EOM fields")
        elif (not isinstance(self.business_day_convention, str)
              or not self.business_day_convention.strip() or type(self.end_of_month) is not bool):
            raise ValueError("term declaration requires business-day convention and EOM flag")
        else:
            identifier = canonical_index_declaration_id(identifier)
        object.__setattr__(self, "identifier", identifier)


# Native ORE indexparser.cpp routes these families to the corresponding
# QuantLib constructors. Unlike the older five-ccy list, additional standard
# families are admitted through their actual constructors, not guessed lags.
_DIRECT_TERM = {
    "AUD-BBSW": "Bbsw", "AUD-LIBOR": "AUDLibor",
    "EUR-EURIBOR365": "Euribor365", "EUR-LIBOR": "EURLibor",
    "CAD-CDOR": "Cdor", "CAD-LIBOR": "CADLibor",
    "CNY-SHIBOR": "Shibor", "JPY-TIBOR": "Tibor", "SEK-LIBOR": "SEKLibor",
    "DKK-LIBOR": "DKKLibor", "PLN-WIBOR": "Wibor",
    "ZAR-JIBAR": "Jibar", "RON-ROBOR": "Robor",
}
# Exact QuantExt constructor fields from the pinned headers (family name,
# settlement, QL calendar, day counter, roll, EOM). Do not substitute the
# similarly named modern QL Bkbm/Nibor where their conventions differ.
_EXT_TERM = {
    "NZD-BKBM": ("NZD-BKBM", 2, "NZD", "ACT/ACT", "MF", False),
    "NOK-NIBOR": ("NOK-NIBOR", 2, "NOK", "ACT/360", "MF", False),
    "SGD-SIBOR": ("SGD-SIBOR", 2, "SGD", "ACT/365F", "MF", False),
    "SGD-SOR": ("SGD-SOR", 2, "SGD", "ACT/365F", "MF", False),
    "HKD-HIBOR": ("HKD-HIBOR", 0, "HKD", "ACT/365F", "MF", False),
}


def _term_factory(family: str, tenor: str) -> IndexFactory:
    period = index_period(tenor)
    if family in _DIRECT_TERM:
        constructor = getattr(ql, _DIRECT_TERM[family], None)
        if constructor is None:
            raise ValueError(f"registered index {family!r} is unavailable in this QuantLib build")
        return lambda handle: constructor(period, handle)
    if family in _EXT_TERM:
        display, fixing_days, calendar, clock, convention, eom = _EXT_TERM[family]
        return lambda handle: ql.IborIndex(
            display, period, fixing_days, _explicit_currency(family[:3]),
            _override_calendar(calendar), _override_bdc(convention), eom,
            day_counter(clock), handle)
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
    "AUD-AONIA": lambda handle: ql.Aonia(handle),
    # ORE indexparser.cpp: native QuantLib Nzocr and QuantExt HKDHonia.
    "NZD-OCR": lambda handle: ql.Nzocr(handle),
    "HKD-HONIA": lambda handle: ql.OvernightIndex(
        "HKDHonia", 0, ql.HKDCurrency(), ql.HongKong(), ql.Actual365Fixed(), handle),
    # Pinned QuantExt corra.hpp, chfsaron.hpp and sora.hpp.
    "CAD-CORRA": lambda handle: ql.OvernightIndex(
        "CORRA", 0, ql.CADCurrency(), ql.Canada(), ql.Actual365Fixed(), handle),
    "CHF-SARON": lambda handle: ql.OvernightIndex(
        "CHF-SARON", 0, ql.CHFCurrency(), ql.Switzerland(), ql.Actual360(), handle),
    "SGD-SORA": lambda handle: ql.OvernightIndex(
        "SGD-SORA", 0, ql.SGDCurrency(), ql.Singapore(), ql.Actual365Fixed(), handle),
}


def find_index_override(name: str, *, tenor: str | None = None,
                        overrides: Mapping[str, IndexOverrideSpec] | None = None
                        ) -> IndexOverrideSpec | None:
    """Look up an explicitly configured ID before resolving its economics."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("index name must be non-empty")
    key = name.strip().upper()
    if tenor is not None and (not isinstance(tenor, str) or not tenor.strip()):
        raise ValueError("index tenor must be non-empty")
    declared = {}
    for raw, declaration in (overrides or {}).items():
        if not isinstance(declaration, IndexOverrideSpec):
            raise TypeError("index override must be a typed declaration")
        identity = raw if raw == declaration.identifier else canonical_index_declaration_id(raw)
        if identity != declaration.identifier or identity in declared:
            raise ValueError("duplicate or mismatched canonical index declaration")
        declared[identity] = declaration
    selected = key
    if tenor is not None and len(key.split("-")) == 2:
        full = f"{key}-{literal_index_tenor(tenor)}"
        if full in declared:
            return declared[full]
        # Explicit overnight declaration takes precedence for its exact name.
        if key in declared:
            return declared[key]
        selected = full
    if selected not in declared and len(selected.split("-")) == 3:
        # A literal noncanonical selected name is not the native canonical
        # registry identity. Fail closed rather than silently ignoring its
        # explicit declaration or renaming the market/fixing key.
        try:
            normalized = canonical_index_declaration_id(selected)
        except ValueError:
            normalized = selected
        if normalized != selected and normalized in declared:
            raise ValueError(
                f"noncanonical selected index {selected!r}; use configured ID {normalized!r}")
    return declared.get(key)


def _canonical_name(name: str, tenor: str | None = None,
                    override: IndexOverrideSpec | None = None) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("index name must be non-empty")
    key = name.strip().upper()
    if tenor is not None and (not isinstance(tenor, str) or not tenor.strip()):
        raise ValueError("index tenor must be non-empty")
    supplied = tenor.strip().upper() if tenor is not None else None
    if override is not None:
        if not isinstance(override, IndexOverrideSpec):
            raise TypeError("index override must be a typed declaration")
        if supplied is not None:
            if override.overnight:
                raise ValueError(f"overnight index {key} does not accept a tenor")
            if len(key.split("-")) == 2:
                key = f"{key}-{literal_index_tenor(supplied)}"
            elif not key.endswith(f"-{canonical_index_tenor(supplied)}"):
                raise ValueError(f"index tenor mismatch: {key} does not match {supplied}")
        if key != override.identifier:
            raise ValueError(f"index override {override.identifier!r} does not match {key!r}")
        return key
    families = _TERM_TENORS.keys() | _DIRECT_TERM.keys() | _EXT_TERM.keys()
    if key in families:
        if supplied is None:
            raise ValueError(f"term tenor is required for index family {key}")
        key = f"{key}-{supplied}"
    elif supplied is not None:
        if key in _OVERNIGHT_FACTORIES:
            raise ValueError(f"overnight index {key} does not accept a tenor")
        if not key.endswith(f"-{supplied}"):
            raise ValueError(f"index tenor mismatch: {key} does not match {supplied}")

    family, separator, period = key.rpartition("-")
    if separator and family in families:
        if family in _TERM_TENORS and period not in _TERM_TENORS[family]:
            raise ValueError(f"unsupported index tenor {period!r} for {family}")
        index_period(period)
        return key
    if key in _OVERNIGHT_FACTORIES:
        return key
    raise ValueError(f"unsupported index {name!r}")


def _override_calendar(name: str) -> ql.Calendar:
    calendar = resolve_calendar(name)
    if calendar is None:
        raise ValueError(f"unsupported index fixing calendar {name!r}")
    return calendar


def _override_bdc(name: str) -> int:
    table = {"F": ql.Following, "FOLLOWING": ql.Following,
             "MF": ql.ModifiedFollowing, "MODIFIEDFOLLOWING": ql.ModifiedFollowing,
             "MODIFIEDF": ql.ModifiedFollowing, "MODFOLLOWING": ql.ModifiedFollowing,
             "P": ql.Preceding, "PRECEDING": ql.Preceding,
             "MP": ql.ModifiedPreceding, "MODIFIEDPRECEDING": ql.ModifiedPreceding,
             "MODIFIEDP": ql.ModifiedPreceding,
             "U": ql.Unadjusted, "UNADJUSTED": ql.Unadjusted,
             "INDIFF": ql.Unadjusted, "NONE": ql.Unadjusted, "NOTAPPLICABLE": ql.Unadjusted,
             "HMMF": ql.HalfMonthModifiedFollowing,
             "HALFMONTHMODIFIEDFOLLOWING": ql.HalfMonthModifiedFollowing,
             "HALFMONTHMF": ql.HalfMonthModifiedFollowing,
             "NEAREST": ql.Nearest}
    try:
        return table[name.strip().upper().replace(" ", "")]
    except KeyError as exc:
        raise ValueError(f"unsupported index business-day convention {name!r}") from exc


def _effective_index(key: str, handle: ql.YieldTermStructureHandle,
                     override: IndexOverrideSpec | None) -> ql.IborIndex:
    if override is None:
        if key in _OVERNIGHT_FACTORIES:
            return _OVERNIGHT_FACTORIES[key](handle)
        family, _, period = key.rpartition("-")
        return _term_factory(family, period)(handle)
    calendar = _override_calendar(override.fixing_calendar)
    clock = day_counter(override.day_counter)
    currency = _explicit_currency(key[:3])
    # QuantLib's global history key is its index.name(), not this source ID.
    # Include the complete declaration (including calendar/lag/roll), so
    # different configured economics cannot accidentally share histories.
    # Aliases resolving the same declaration keep the same history key.
    family = f"INGOT/{key}/{sha256(repr(override).encode()).hexdigest()}"
    if override.overnight:
        return ql.OvernightIndex(family, override.settlement_days, currency,
                                 calendar, clock, handle)
    _, _, period = key.rpartition("-")
    return ql.IborIndex(family, index_period(period), override.settlement_days,
                        currency, calendar, _override_bdc(override.business_day_convention),
                        override.end_of_month, clock, handle)


def make_index(name: str, *, tenor: str | None = None,
               forwarding_curve: ql.YieldTermStructure | ql.YieldTermStructureHandle | None = None,
               override: IndexOverrideSpec | None = None
               ) -> ql.IborIndex:
    """Construct one explicitly supported ORE-named index.

    Term indexes and overnight indexes share this factory so curve helpers,
    fixing projection and contract compilation use the same QuantLib source
    conventions. A bare family name is accepted only with an explicit tenor.
    """
    key = _canonical_name(name, tenor, override)
    handle = (forwarding_curve if isinstance(forwarding_curve, ql.YieldTermStructureHandle)
              else ql.YieldTermStructureHandle(forwarding_curve)
              if forwarding_curve is not None else ql.YieldTermStructureHandle())
    return _effective_index(key, handle, override)


def make_overnight_index(name: str, *, tenor: str | None = None,
                         forwarding_curve: ql.YieldTermStructure | ql.YieldTermStructureHandle | None = None,
                         override: IndexOverrideSpec | None = None
                         ) -> ql.OvernightIndex:
    """Construct a registered overnight index, rejecting term indexes."""
    key = _canonical_name(name, tenor, override)
    index = make_index(key, forwarding_curve=forwarding_curve, override=override)
    if not isinstance(index, ql.OvernightIndex):
        raise ValueError(f"index {key!r} is not overnight")
    return index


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
    key = _canonical_name(name, tenor, override)
    index = make_index(key, override=override)
    family, separator, period = key.rpartition("-")
    is_overnight = isinstance(index, ql.OvernightIndex)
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



def resolve_index_from_map(name: str, *, tenor: str | None = None,
                           overrides: Mapping[str, IndexOverrideSpec] | None = None
                           ) -> IndexConvention:
    """Resolve a named index, preferring a selected exact declaration."""
    return resolve_index(name, tenor=tenor,
                         override=find_index_override(name, tenor=tenor, overrides=overrides))


def resolve_deposit_index(name: str, tenor: str, *,
                          overrides: Mapping[str, IndexOverrideSpec] | None = None
                          ) -> IndexConvention:
    """A deposit quote tenor is a maturity, not an overnight index tenor."""
    declaration = find_index_override(name, overrides=overrides)
    if declaration is not None:
        named = resolve_index(name, override=declaration)
    else:
        try:
            named = resolve_index(name)
        except ValueError:
            named = None
    if named is not None and named.overnight:
        return named
    return resolve_index_from_map(name, tenor=tenor, overrides=overrides)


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


__all__ = ["IndexConvention", "IndexDates", "IndexOverrideSpec", "make_index", "make_overnight_index", "find_index_override",
           "resolve_index", "resolve_index_dates", "resolve_index_from_map", "resolve_deposit_index"]
