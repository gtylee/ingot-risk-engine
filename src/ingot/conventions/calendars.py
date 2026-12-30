"""Shared bounded ORE calendar aliases backed by QuantLib holiday calendars."""
from __future__ import annotations

import re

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


# Pinned OREData/ored/utilities/calendarparser.cpp. These entries use
# actual QuantLib calendar classes, not inferred geography or weekend
# calendars. QuantExt-only calendars are deliberately absent, even if a
# current or future QuantLib happens to provide a similarly named class.
# Pinned QuantExt Switzerland::SettlementImpl has the same holiday rules
# as the existing QuantLib Switzerland default.
_US_CALENDAR_GROUPS = (
    (("US", "USNY", "US-SET", "USSET", "USA", "USD", "UNITEDSTATES",
      "USSETTLEMENT", "UNITEDSTATESSETTLEMENT"),
     lambda: ql.UnitedStates(ql.UnitedStates.Settlement)),
    (("US-FED", "USFED"), lambda: ql.UnitedStates(ql.UnitedStates.FederalReserve)),
    (("US-GOV", "USGOV"), lambda: ql.UnitedStates(ql.UnitedStates.GovernmentBond)),
    (("US-SOFR", "USSOFR"), lambda: ql.UnitedStates(ql.UnitedStates.SOFR)),
    (("US-NERC", "USNERC"), lambda: ql.UnitedStates(ql.UnitedStates.NERC)),
    (("US-NYSE", "USNYSE"), lambda: ql.UnitedStates(ql.UnitedStates.NYSE)),
)

_CALENDAR_GROUPS = (
    (("TARGET", "TGT", "EUTA", "EUR"), "TARGET"),
    (("UK", "GBLO", "GBP", "GB", "GBR", "UNITEDKINGDOM", "UKSET",
      "UKSETTLEMENT", "UNITEDKINGDOMSETTLEMENT"), "UnitedKingdom"),
    *_US_CALENDAR_GROUPS,
    (("CHF", "ZUB", "CHZU", "CH", "CHE", "SWITZERLAND"), "Switzerland"),
    (("JPY", "JP", "JAPAN", "JPTO", "JPN"), "Japan"),
    (("AUD", "AU", "AUS", "AUSTRALIA"), "Australia"),
    (("CAD", "CA", "CAN", "CATO", "CANADA"), "Canada"),
    (("NZD", "NZ", "NZL"), "NewZealand"),
    (("HKD", "HK", "HKG"), "HongKong"),
    (("SGD", "SG", "SGP"), "Singapore"),
    (("NOK", "NO", "NOR", "NORWAY"), "Norway"),
    (("SEK", "SE", "SS", "SEST", "SWE", "SWEDEN"), "Sweden"),
    (("DKK", "DK", "DNK", "DENMARK"), "Denmark"),
    (("PLN", "PL", "POL"), "Poland"),
    (("CZK", "CZ", "CZE"), "CzechRepublic"),
    (("HUF", "HU", "HUN"), "Hungary"),
    (("ZAR", "ZA", "ZAF"), "SouthAfrica"),
    (("RUB", "RU", "RUS"), "Russia"),
    (("BRL", "BR", "BRA"), "Brazil"),
    (("MXN", "MX", "MEX"), "Mexico"),
    (("ARS", "AR", "ARG"), "Argentina"),
    (("CLP", "CL", "CHL"), "Chile"),
    (("CNY", "CNH", "CN", "CHN"), "China"),
    (("CN-IB",), lambda: ql.China(ql.China.IB)),
    (("KRW", "KR", "KOR"), lambda: ql.SouthKorea(ql.SouthKorea.Settlement)),
    (("TWD", "TW", "TWN"), "Taiwan"),
    (("THB", "TH", "THA"), "Thailand"),
    (("INR", "IN", "IND"), "India"),
    (("IDR", "ID", "IDN"), "Indonesia"),
    (("ILS", "IL", "ISR"), "Israel"),
    (("TRY", "TR", "TUR", "TRIS"), "Turkey"),
    (("SAR", "SAU"), "SaudiArabia"),
    (("RON", "RO", "ROU"), "Romania"),
    (("UAH", "UA", "UKR"), "Ukraine"),
    (("ISK", "IS", "ISL"), "Iceland"),
    (("BWP", "BW", "BWA"), "Botswana"),
    (("FI", "FIN"), "Finland"),
    (("IT", "ITA", "ITL"), "Italy"),
    (("DE", "DEU", "GERMANY", "GERMANSETTLEMENT", "FRA"),
     lambda: ql.Germany(ql.Germany.Settlement)),
)
_CALENDAR_ALIASES = {alias: factory for aliases, factory in _CALENDAR_GROUPS for alias in aliases}

# Exact UnitedStates entries in pinned OREData/ored/utilities/calendarparser.cpp.
_ORE_US_CALENDAR_NAMES = frozenset({
    "US", "USNY", "US-SET", "USA", "USD", "NYB", "US settlement",
    "US-FED", "US-GOV", "US-SOFR", "SOFR fixing calendar", "US-NERC",
    "US-NYSE", "XNYS", "New York stock exchange", "US with Libor impact",
})
_US_CALENDAR_ALIASES = frozenset(alias for aliases, _ in _US_CALENDAR_GROUPS for alias in aliases)


def has_non_ore_us_calendar_spelling(name: str) -> bool:
    """Identify US convenience aliases in source XML, including joint components."""
    for part in re.split(r"[,()]", name):
        token = part.strip()
        if token.upper().replace(" ", "") in _US_CALENDAR_ALIASES and token not in _ORE_US_CALENDAR_NAMES:
            return True
    return False


def _named_calendar(name: str) -> ql.Calendar | None:
    """Resolve explicit ORE spellings and normalized Python convenience aliases."""
    key = name.strip().upper().replace(" ", "")
    constructor = _CALENDAR_ALIASES.get(key)
    if constructor is not None:
        factory = getattr(ql, constructor, None) if isinstance(constructor, str) else constructor
        if factory is None:
            return None
        try:
            return factory()
        except AttributeError:
            # Do not invent a fallback for a calendar absent from this
            # QuantLib distribution or version.
            return None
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
    names = calendar_tokens(name)
    if len(names) < 2:
        return None
    calendars = [_named_calendar(part) for part in names]
    if any(calendar is None for calendar in calendars):
        return None
    return ql.JointCalendar(calendars, ql.JoinHolidays)


def calendar_tokens(name: str) -> tuple[str, ...]:
    """Native ORE drops joint rule labels; retain actual explicit components."""
    parts = name.strip().upper().replace("(", ",").replace(")", ",").split(",")
    return tuple(part.strip() for part in parts if part.strip()
                 and part.strip() not in {"JOINHOLIDAYS", "JOINBUSINESSDAYS"})


__all__ = ["resolve_calendar", "resolve_simple_calendar", "calendar_tokens",
           "has_non_ore_us_calendar_spelling"]
