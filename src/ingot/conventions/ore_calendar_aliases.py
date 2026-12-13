"""Exact native spellings for the bounded primitive calendar proof."""
from __future__ import annotations

import QuantLib as ql

from ingot.conventions.calendars import resolve_calendar

# Pinned OREData/ored/utilities/calendarparser.cpp registers literal aliases
# and the native calendar object's name(). Reuse INGOT's existing primitive
# constructors, but never its case/space normalization as source admission.
# Deliberately no custom, amended, joint, or alternative exchange calendars.
_PRIMITIVE_NAMES = (
    ("TARGET", "TGT", "EUTA", "EUR"),
    ("UK", "GBLO", "GBP", "GB", "GBR", "GBp", "GBX", "LNB", "UK settlement"),
    ("US", "USNY", "US-SET", "USA", "USD", "NYB", "US settlement"),
    ("US-FED", "Federal Reserve Bankwire System"),
    ("US-GOV", "US government bond market"),
    ("US-SOFR", "SOFR fixing calendar"),
    ("US-NERC", "North American Energy Reliability Council"),
    ("US-NYSE", "XNYS", "New York stock exchange"),
    ("CHF", "ZUB", "CHZU", "CH", "CHE", "Switzerland"),
    ("JPY", "JP", "Japan", "JPTO", "JPN", "TKB"),
    ("AUD", "AU", "AUS", "Australia", "Australia settlement", "SYB"),
    ("CAD", "CA", "CAN", "CATO", "Canada", "TRB"),
    ("NZD", "NZ", "NZL", "New Zealand (Wellington)"),
    ("HKD", "HK", "HKG", "Hong Kong stock exchange"),
    ("SGD", "SG", "SGP", "Singapore exchange"),
    ("NOK", "NO", "NOR", "Norway"),
    ("SEK", "SE", "SS", "SEST", "SWE", "Sweden"),
    ("DKK", "DK", "DNK", "Denmark", "DEN"),
    ("PLN", "PL", "POL", "Poland Settlement"),
    ("CZK", "CZ", "CZE", "Prague stock exchange"),
    ("HUF", "HU", "HUN", "Hungary"),
    ("ZAR", "ZA", "ZAF", "SA", "ZAc", "ZAC", "ZAX", "South Africa"),
    ("RUB", "RU", "RUS", "Russian settlement"),
    ("BRL", "BR", "BRA", "Brazil"),
    ("MXN", "MX", "MEX", "Mexican stock exchange"),
    ("ARS", "AR", "ARG", "Buenos Aires stock exchange"),
    ("CLP", "CL", "CHL", "Santiago Stock Exchange"),
    ("CNY", "CNH", "CN", "CHN", "XSHG", "Shanghai stock exchange"),
    ("CN-IB", "China inter bank market"),
    ("KRW", "KR", "KOR", "South-Korean settlement"),
    ("TWD", "TW", "TWN", "Taiwan stock exchange"),
    ("THB", "TH", "THA", "Thailand stock exchange"),
    ("INR", "IN", "IND", "National Stock Exchange of India"),
    ("IDR", "ID", "IDN", "Jakarta stock exchange"),
    ("ILS", "IL", "ISR", "ILa", "ILX", "ILs", "ILA", "Tel Aviv stock exchange"),
    ("TRY", "TR", "TUR", "TRIS", "Turkey"),
    ("SAR", "SAU", "Tadawul"),
    ("RON", "RO", "ROU", "Bucharest stock exchange"),
    ("UAH", "UA", "UKR", "Ukrainian stock exchange"),
    ("ISK", "IS", "ISL", "Iceland stock exchange"),
    ("BWP", "BW", "BWA", "Botswana"),
    ("FI", "FIN", "Finland"),
    ("IT", "ITA", "ITL", "Italian settlement"),
    ("DE", "DEU", "FRA", "German settlement"),
    ("WeekendsOnly", "UNMAPPED", "weekends only"),
    ("NullCalendar", "Null"),
)
_EXACT_PRIMITIVES = {name: group[0] for group in _PRIMITIVE_NAMES for name in group}


def resolve_exact_ore_primitive_calendar(name: str) -> ql.Calendar | None:
    """Resolve only a represented literal ORE primitive, without name fallback."""
    primitive = _EXACT_PRIMITIVES.get(name)
    return None if primitive is None else resolve_calendar(primitive)
