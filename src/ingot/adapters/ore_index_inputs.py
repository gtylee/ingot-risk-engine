"""Resolve selected ORE index definitions and explicit IborIndex overrides."""
from __future__ import annotations

from typing import Mapping
import xml.etree.ElementTree as ET

from ingot.conventions.indices import IndexOverrideSpec, resolve_index
from ingot.conventions.index_identity import canonical_index_declaration_id, literal_index_tenor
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


def index_override(root: ET.Element, identifier: str, *,
                   allow_overnight: bool = False) -> IndexOverrideSpec | None:
    """Parse exact selected ORE definitions, not inferred index economics.

    Advanced routes must explicitly opt into overnight overrides once their
    downstream coupon/valuation semantics have been validated.
    """
    identifier = identifier.strip().upper()
    try:
        canonical_requested = canonical_index_declaration_id(identifier)
    except ValueError:
        canonical_requested = identifier
    matches = []
    for tag in ("IborIndex", "OvernightIndex"):
        for node in root.findall(f"./{tag}"):
            raw_id = (node.findtext("./Id") or "").strip().upper()
            if not raw_id:
                continue
            if tag == "IborIndex":
                try:
                    declared_id = canonical_index_declaration_id(raw_id)
                except ValueError as exc:
                    if raw_id == identifier:
                        raise UnsupportedInputError(f"invalid IborIndex ID {raw_id!r}: {exc}") from exc
                    continue
            else:
                declared_id = raw_id
            if declared_id == canonical_requested:
                matches.append((tag, node))
    if matches and canonical_requested != identifier:
        raise UnsupportedInputError(
            f"noncanonical selected index {identifier!r}; use configured ID {canonical_requested!r}")
    if len(matches) > 1:
        raise UnsupportedInputError(f"index override {identifier!r} is duplicated")
    if not matches:
        return None
    tag, node = matches[0]
    overnight = tag == "OvernightIndex"
    if overnight and not allow_overnight:
        raise UnsupportedInputError(f"selected OvernightIndex override {identifier!r} is unsupported")
    required = {"Id", "DayCounter", "FixingCalendar", "SettlementDays"}
    if not overnight:
        required |= {"BusinessDayConvention", "EndOfMonth"}
    tags = [child.tag for child in node]
    if len(tags) != len(set(tags)) or set(tags) - required:
        raise UnsupportedInputError(f"{tag} override {identifier!r} has duplicate or unsupported fields")
    fields = {key: (node.findtext(f"./{key}") or "").strip() for key in required}
    missing = sorted(key for key, value in fields.items() if not value)
    if missing:
        raise UnsupportedInputError(f"{tag} override {identifier!r} lacks {', '.join(missing)}")
    try:
        result = IndexOverrideSpec(
            identifier, fields["FixingCalendar"], fields["DayCounter"],
            int(fields["SettlementDays"]), fields.get("BusinessDayConvention"),
            None if overnight else _bool_value(node, "EndOfMonth", False, f"{tag} override {identifier}"),
            overnight=overnight)
        resolve_index(identifier, override=result)
        return result
    except ValueError as exc:
        raise UnsupportedInputError(f"invalid {tag} override {identifier!r}: {exc}") from exc


def resolve_configured_index(root: ET.Element, name: str, *, tenor: str | None = None,
                             allow_overnight: bool = False):
    """Resolve source definition first; return both convention and declaration."""
    key = name.strip().upper()
    full = key if tenor is None or len(key.split("-")) != 2 else f"{key}-{literal_index_tenor(tenor)}"
    override = index_override(root, full, allow_overnight=allow_overnight)
    if override is None and full != key:
        override = index_override(root, key, allow_overnight=allow_overnight)
    return resolve_index(name, tenor=tenor, override=override), override


def validate_term_index(index_name: str, currency: str, identifier: str,
                        conventions: ET.Element,
                        index_overrides: dict[str, IndexOverrideSpec]) -> str:
    try:
        resolved, override = resolve_configured_index(conventions, index_name)
    except ValueError as exc:
        raise UnsupportedInputError(
            f"unsupported term index {index_name!r} in convention {identifier!r}: {exc}") from exc
    if resolved.overnight or resolved.currency != currency:
        raise UnsupportedInputError(
            f"term index {index_name!r} does not match selected curve currency {currency}")
    if override is not None:
        index_overrides[resolved.name] = override
    return resolved.name


def _requested_index_ids(request: RunRequest,
                         selected_forwards: Mapping[str, str], conventions: ET.Element) -> set[str]:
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
            result.add(resolve_configured_index(conventions, name, tenor=tenor)[0].name)
        except ValueError as exc:
            raise UnsupportedInputError(
                f"unsupported selected or traded index {name!r}: {exc}") from exc
    return result


def resolve_index_overrides(request: RunRequest,
                            selected_forwards: Mapping[str, str]) -> dict[str, IndexOverrideSpec]:
    """Resolve ORE overrides for every selected curve and traded floating index."""
    conventions = ET.parse(request.conventions_file).getroot()
    result: dict[str, IndexOverrideSpec] = {}
    for index_id in sorted(_requested_index_ids(request, selected_forwards, conventions)):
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


__all__ = ["index_override", "resolve_index_overrides",
           "validate_term_index", "resolve_configured_index"]
