"""XML and QuantLib date conventions shared by exercise input adapters."""
from __future__ import annotations

from datetime import date, datetime
import re
import xml.etree.ElementTree as ET

import QuantLib as ql

_BDCS = {
    "F": (ql.Following, "Following"), "FOLLOWING": (ql.Following, "Following"),
    "MF": (ql.ModifiedFollowing, "ModifiedFollowing"),
    "MODIFIEDFOLLOWING": (ql.ModifiedFollowing, "ModifiedFollowing"),
    "MODIFIED FOLLOWING": (ql.ModifiedFollowing, "ModifiedFollowing"),
    "MODFOLLOWING": (ql.ModifiedFollowing, "ModifiedFollowing"),
    "P": (ql.Preceding, "Preceding"), "PRECEDING": (ql.Preceding, "Preceding"),
    "MP": (ql.ModifiedPreceding, "ModifiedPreceding"),
    "MODIFIEDPRECEDING": (ql.ModifiedPreceding, "ModifiedPreceding"),
    "MODIFIED PRECEDING": (ql.ModifiedPreceding, "ModifiedPreceding"),
    "U": (ql.Unadjusted, "Unadjusted"), "UNADJUSTED": (ql.Unadjusted, "Unadjusted"),
    "INDIFF": (ql.Unadjusted, "Unadjusted"), "NONE": (ql.Unadjusted, "Unadjusted"),
    "HMMF": (ql.HalfMonthModifiedFollowing, "HalfMonthModifiedFollowing"),
    "HALFMONTHMODIFIEDFOLLOWING": (ql.HalfMonthModifiedFollowing, "HalfMonthModifiedFollowing"),
    "NEAREST": (ql.Nearest, "Nearest"),
}
_DATE_PATTERN = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")


def _calendar_date(value: date, label: str) -> ql.Date:
    if not isinstance(value, date) or isinstance(value, datetime):
        raise ValueError(f"{label} must be a calendar date")
    return ql.Date(value.day, value.month, value.year)


def _python_date(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _parse_date(text: str, label: str) -> date:
    if not isinstance(text, str) or _DATE_PATTERN.fullmatch(text.strip()) is None:
        raise ValueError(f"ORE {label} must be YYYY-MM-DD")
    try:
        result = date.fromisoformat(text.strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"ORE {label} must be YYYY-MM-DD") from exc
    return result


def _single(parent: ET.Element, name: str, *, required: bool = False) -> ET.Element | None:
    matches = parent.findall(name)
    if len(matches) > 1 or (required and not matches):
        raise ValueError(f"ORE {parent.tag} requires at most one {name}" if not required
                         else f"ORE {parent.tag} requires exactly one {name}")
    return matches[0] if matches else None


def _text(parent: ET.Element, name: str, default: str | None = None) -> str | None:
    node = _single(parent, name)
    if node is None:
        return default
    value = (node.text or "").strip()
    return value if value else default


def _bool(value: str | None, *, default: bool) -> bool:
    if value is None:
        return default
    parsed = {"Y": True, "YES": True, "TRUE": True, "1": True,
              "N": False, "NO": False, "FALSE": False, "0": False}
    try:
        return parsed[value.strip().upper()]
    except KeyError as exc:
        raise ValueError(f"unsupported ORE boolean {value!r}") from exc


def _convention(value: str | None, *, default: str) -> tuple[int, str]:
    raw = default if value is None else value
    try:
        return _BDCS[raw.strip().upper()]
    except KeyError as exc:
        raise ValueError(f"unsupported ORE business-day convention {raw!r}") from exc


def _calendar(name: str | None, resolver) -> tuple[ql.Calendar, str | None]:
    if name is None:
        return ql.NullCalendar(), None
    try:
        result = resolver(name)
    except Exception as exc:
        raise ValueError(f"ORE exercise calendar {name!r} is unresolved") from exc
    if not isinstance(result, ql.Calendar):
        raise ValueError(f"calendar resolver did not resolve ORE exercise calendar {name!r}")
    return result, name
