"""Role-specific ORE TodayMarket selector and object fallback resolution."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET


class MarketSelectionError(ValueError):
    """A raw market selector is ambiguous or lacks a declared dependency."""


ROLES = frozenset({"pricing", "lgmcalibration", "fxcalibration", "eqcalibration",
                   "simulation", "sensitivity"})
OBJECTS = {
    "DiscountingCurves": ("DiscountingCurve", "currency"),
    "IndexForwardingCurves": ("Index", "name"),
    "YieldCurves": ("YieldCurve", "name"),
    "FxSpots": ("FxSpot", "pair"),
    "FxVolatilities": ("FxVolatility", "pair"),
    "SwaptionVolatilities": ("SwaptionVolatility", "currency"),
    "CapFloorVolatilities": ("CapFloorVolatility", "currency"),
    "DefaultCurves": ("DefaultCurve", "name"),
}


@dataclass(frozen=True, slots=True)
class ResolvedObjectMapping:
    object_type: str
    selected_id: str
    values: Mapping[str, str]
    source_ids: Mapping[str, str]

    def __post_init__(self):
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))
        object.__setattr__(self, "source_ids", MappingProxyType(dict(self.source_ids)))


@dataclass(frozen=True, slots=True)
class ResolvedMarketRole:
    role: str
    requested_configuration: str
    selected_configuration: str
    objects: Mapping[str, ResolvedObjectMapping]

    def __post_init__(self):
        object.__setattr__(self, "objects", MappingProxyType(dict(self.objects)))


def _unique(root: ET.Element, tag: str, identifier: str) -> ET.Element | None:
    found = [node for node in root.findall(tag) if node.get("id", "default") == identifier]
    if len(found) > 1:
        raise MarketSelectionError(f"duplicate {tag} id={identifier!r}")
    return found[0] if found else None


def _section(root: ET.Element, section: str, identifier: str) -> dict[str, tuple[str, str]]:
    node = _unique(root, section, identifier)
    if node is None:
        return {}
    child_tag, key_attribute = OBJECTS[section]
    result = {}
    for child in node:
        if child.tag != child_tag or set(child.attrib) != {key_attribute}:
            raise MarketSelectionError(f"unsupported {section} child in id={identifier!r}")
        raw_key = child.get(key_attribute, "").strip()
        key = raw_key
        if section in {"DiscountingCurves", "FxSpots", "FxVolatilities", "SwaptionVolatilities", "CapFloorVolatilities"}:
            key = key.upper()
        value = (child.text or "").strip()
        if not key or not value or key in result:
            raise MarketSelectionError(f"empty or duplicate {section} key {key!r}")
        result[key] = (value, raw_key)
    return result


def _overlay(section: str, default_id: str, section_id: str,
             fallback: dict[str, tuple[str, str]],
             chosen: dict[str, tuple[str, str]]) -> tuple[dict[str, str], dict[str, str]]:
    if section in {"DiscountingCurves", "FxSpots", "FxVolatilities"} and section_id != default_id:
        for selected_key in chosen:
            for default_key in fallback:
                if selected_key == default_key and chosen[selected_key][1] != fallback[default_key][1]:
                    raise MarketSelectionError(f"ambiguous {section} key {selected_key!r} across selected and default sections")
    values = {key: value for key, (value, _) in fallback.items()}
    sources = {key: default_id for key in fallback}
    values.update({key: value for key, (value, _) in chosen.items()})
    sources.update({key: section_id for key in chosen})
    return values, sources


def _configuration(root: ET.Element, identifier: str) -> dict[str, str] | None:
    node = _unique(root, "Configuration", identifier)
    if node is None:
        return None
    result = {}
    for child in node:
        if not child.tag.endswith("Id") or child.attrib:
            raise MarketSelectionError(f"unsupported Configuration field {child.tag!r}")
        section = child.tag[:-2]
        if section not in OBJECTS or section in result:
            raise MarketSelectionError(f"unknown or duplicate market object selector {child.tag!r}")
        value = (child.text or "").strip()
        if not value:
            raise MarketSelectionError(f"empty market object selector {child.tag!r}")
        result[section] = value
    return result


def resolve_market_roles(run_root: ET.Element, market_file: Path) -> Mapping[str, ResolvedMarketRole]:
    """Resolve each Markets role independently, retaining per-key fallbacks.

    ORE adds a default configuration if absent. Its MarketImpl lookup falls
    back to the default object for a missing named key. This resolver records
    both selected section IDs and the actual source section for every key.
    """
    markets = run_root.find("Markets")
    if markets is None:
        raise MarketSelectionError("Markets section is required")
    selected = {}
    for node in markets:
        if node.tag != "Parameter" or set(node.attrib) != {"name"}:
            raise MarketSelectionError("unsupported Markets selector element")
        role = node.get("name", "").strip()
        value = (node.text or "").strip()
        if role not in ROLES or not value or role in selected:
            raise MarketSelectionError(f"unknown, empty or duplicate Markets selector {role!r}")
        selected[role] = value
    if "pricing" not in selected:
        raise MarketSelectionError("Markets pricing selector is required")
    path = Path(market_file)
    if path.is_symlink() or not path.is_file():
        raise MarketSelectionError("market configuration must be a regular raw file")
    try:
        root = ET.fromstring(path.read_bytes())
    except ET.ParseError as exc:
        raise MarketSelectionError("invalid raw TodayMarket XML") from exc
    if root.tag != "TodaysMarket":
        raise MarketSelectionError("TodaysMarket root is required")
    default = _configuration(root, "default") or {}
    default_sections = {section: default.get(section, "default") for section in OBJECTS}
    result = {}
    for role, requested in selected.items():
        explicit = _configuration(root, requested)
        configuration = requested if explicit is not None else "default"
        choices = explicit if explicit is not None else default
        objects = {}
        for section in OBJECTS:
            default_id = default_sections[section]
            section_id = choices.get(section, default_id)
            fallback = _section(root, section, default_id)
            chosen = _section(root, section, section_id)
            values, sources = _overlay(section, default_id, section_id, fallback, chosen)
            objects[section] = ResolvedObjectMapping(section, section_id, values, sources)
        forwarding = objects["IndexForwardingCurves"]
        yields = objects["YieldCurves"]
        if forwarding.selected_id == yields.selected_id:
            overlaps = {key.upper() for key in forwarding.values} & {key.upper() for key in yields.values}
            if overlaps:
                raise MarketSelectionError(f"IndexForwardingCurves/YieldCurves name overlap in id={forwarding.selected_id!r}: {sorted(overlaps)}")
        result[role] = ResolvedMarketRole(role, requested, configuration, objects)
    return MappingProxyType(result)


def resolve_pricing_configuration(market_file: Path, requested: str) -> ResolvedMarketRole:
    """Resolve the same role mapping for a typed request after XML parsing."""
    if not isinstance(requested, str) or not requested.strip():
        raise MarketSelectionError("pricing market selector is required")
    root = ET.Element("ORE")
    markets = ET.SubElement(root, "Markets")
    ET.SubElement(markets, "Parameter", name="pricing").text = requested
    return resolve_market_roles(root, market_file)["pricing"]


__all__ = ["MarketSelectionError", "ResolvedObjectMapping", "ResolvedMarketRole",
           "resolve_market_roles", "resolve_pricing_configuration"]
