"""Resolve selected ORE index definitions and explicit IborIndex overrides."""
from __future__ import annotations

from typing import Mapping
import xml.etree.ElementTree as ET

from ingot.conventions.indices import IndexOverrideSpec, resolve_index
from ingot.domain import CapFloorTrade, RunRequest, Swap
from ingot.errors import UnsupportedInputError


def _bool_value(node: ET.Element, name: str, default: bool, label: str) -> bool:
    value = node.findtext(f"./{name}")
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"true", "yes", "1", "y"}:
        return True
    if normalized in {"false", "no", "0", "n"}:
        return False
    raise UnsupportedInputError(f"invalid {label} boolean {value!r}")


def index_override(root: ET.Element, identifier: str) -> IndexOverrideSpec | None:
    """Parse selected term overrides; reject unrepresented overnight overrides."""
    identifier = identifier.strip().upper()
    overnight = [node for node in root.findall("./OvernightIndex")
                 if (node.findtext("./Id") or "").strip().upper() == identifier]
    if overnight:
        raise UnsupportedInputError(
            f"selected OvernightIndex override {identifier!r} is unsupported")
    matches = [node for node in root.findall("./IborIndex")
               if (node.findtext("./Id") or "").strip().upper() == identifier]
    if len(matches) > 1:
        raise UnsupportedInputError(f"IborIndex override {identifier!r} is duplicated")
    if not matches:
        return None
    node = matches[0]
    day_counter = (node.findtext("./DayCounter") or "").strip()
    fixing_calendar = (node.findtext("./FixingCalendar") or "").strip()
    convention = (node.findtext("./BusinessDayConvention") or "").strip()
    settlement_text = (node.findtext("./SettlementDays") or "").strip()
    if not day_counter or not fixing_calendar or not convention or not settlement_text:
        raise UnsupportedInputError(f"IborIndex override {identifier!r} lacks required source fields")
    try:
        settlement_days = int(settlement_text)
    except ValueError as exc:
        raise UnsupportedInputError(
            f"IborIndex override {identifier!r} has invalid SettlementDays") from exc
    if settlement_days < 0:
        raise UnsupportedInputError(f"IborIndex override {identifier!r} has invalid SettlementDays")
    if node.findtext("./EndOfMonth") is None:
        raise UnsupportedInputError(f"IborIndex override {identifier!r} lacks EndOfMonth")
    return IndexOverrideSpec(
        identifier, fixing_calendar, day_counter, settlement_days, convention,
        _bool_value(node, "EndOfMonth", False, f"IborIndex override {identifier}"))


def resolved_index_id(name: str, tenor: str) -> str:
    try:
        return resolve_index(name, tenor=tenor).name
    except ValueError as exc:
        raise UnsupportedInputError(
            f"unsupported deposit index {name!r} for tenor {tenor!r}: {exc}") from exc


def validate_term_index(index_name: str, currency: str, identifier: str,
                        conventions: ET.Element,
                        index_overrides: dict[str, IndexOverrideSpec]) -> str:
    try:
        resolved = resolve_index(index_name)
    except ValueError as exc:
        raise UnsupportedInputError(
            f"unsupported term index {index_name!r} in convention {identifier!r}") from exc
    if resolved.overnight or resolved.currency != currency:
        raise UnsupportedInputError(
            f"term index {index_name!r} does not match selected curve currency {currency}")
    override = index_override(conventions, resolved.name)
    if override is not None:
        index_overrides[resolved.name] = override
    return resolved.name


def _requested_index_ids(request: RunRequest,
                         selected_forwards: Mapping[str, str]) -> set[str]:
    """Resolve selected and traded indexes independently of curve recipes."""
    names: list[tuple[str, str | None]] = [(name, None) for name in selected_forwards]
    for trade in request.portfolio:
        if isinstance(trade, Swap):
            names.extend((leg.index, leg.tenor) for leg in trade.legs
                         if leg.leg_type == "float" and leg.index)
        elif isinstance(trade, CapFloorTrade):
            names.append((trade.index, None if trade.in_arrears else trade.index_period))
    result: set[str] = set()
    for name, tenor in names:
        try:
            result.add(resolve_index(name, tenor=tenor).name)
        except ValueError as exc:
            raise UnsupportedInputError(
                f"unsupported selected or traded index {name!r}: {exc}") from exc
    return result


def resolve_index_overrides(request: RunRequest,
                            selected_forwards: Mapping[str, str]) -> dict[str, IndexOverrideSpec]:
    """Resolve ORE overrides for every selected curve and traded floating index."""
    conventions = ET.parse(request.conventions_file).getroot()
    result: dict[str, IndexOverrideSpec] = {}
    for index_id in sorted(_requested_index_ids(request, selected_forwards)):
        override = index_override(conventions, index_id)
        if override is None:
            continue
        try:
            resolve_index(index_id, override=override)
        except ValueError as exc:
            raise UnsupportedInputError(
                f"unsupported IborIndex override for selected/traded index {index_id!r}: {exc}") from exc
        result[index_id] = override
    return result


__all__ = ["index_override", "resolved_index_id", "resolve_index_overrides",
           "validate_term_index"]
