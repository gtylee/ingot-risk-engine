"""Narrow typed overlay for selected ordinary YieldCurve definitions."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from ingot.errors import UnsupportedInputError


def overlay_curve_config_override(
        base: ET.Element, override_path: Path) -> tuple[ET.Element, frozenset[str]]:
    """Apply the ordinary pricing route's typed YieldCurve-by-ID overlay."""
    try:
        override = ET.parse(override_path).getroot()
    except (OSError, ET.ParseError) as exc:
        raise UnsupportedInputError(f"invalid curveConfigOverride: {exc}") from exc
    if override.tag != "CurveConfiguration" or override.attrib:
        raise UnsupportedInputError("curveConfigOverride must have a CurveConfiguration root")
    override_families: dict[str, ET.Element] = {}
    for family in list(override):
        if family.tag in override_families:
            raise UnsupportedInputError(f"curveConfigOverride has duplicate {family.tag} families")
        override_families[family.tag] = family
    base_family_nodes: dict[str, ET.Element] = {}
    for family in list(base):
        if family.tag in base_family_nodes:
            raise UnsupportedInputError(f"base curve configuration has duplicate {family.tag} families")
        base_family_nodes[family.tag] = family
    for family_name, family in override_families.items():
        if family_name == "YieldCurves":
            continue
        original = base_family_nodes.get(family_name)
        if (original is None
                or ET.tostring(original, encoding="utf-8") != ET.tostring(family, encoding="utf-8")):
            raise UnsupportedInputError(
                f"curveConfigOverride changed unsupported family {family_name!r} on ordinary pricing")
    families = [family for name, family in override_families.items() if name == "YieldCurves"]
    if len(families) > 1:
        raise UnsupportedInputError("curveConfigOverride has duplicate YieldCurves families")
    entries = list(families[0]) if families else []
    if families and families[0].attrib:
        raise UnsupportedInputError("curveConfigOverride YieldCurves family has unsupported attributes")
    if any(node.tag != "YieldCurve" or node.attrib for node in entries):
        raise UnsupportedInputError("curveConfigOverride YieldCurves contains an unsupported entry")
    override_by_id: dict[str, ET.Element] = {}
    for node in entries:
        ids = node.findall("./CurveId")
        curve_id = (ids[0].text or "").strip() if len(ids) == 1 else ""
        child_names = [item.tag for item in node]
        if (not curve_id or ids[0].attrib or list(ids[0])
                or len(child_names) != len(set(child_names))):
            raise UnsupportedInputError(
                "curveConfigOverride YieldCurve IDs must be unique and have one CurveId")
        if curve_id in override_by_id:
            raise UnsupportedInputError(f"duplicate curveConfigOverride YieldCurve ID {curve_id!r}")
        override_by_id[curve_id] = node

    base_families = base.findall("./YieldCurves")
    if len(base_families) > 1:
        raise UnsupportedInputError("base curve configuration has duplicate YieldCurves families")
    if not base_families:
        if entries:
            base_families = [ET.SubElement(base, "YieldCurves")]
        else:
            return base, frozenset()
    base_entries = base_families[0]
    existing: dict[str, ET.Element] = {}
    for node in base_entries.findall("./YieldCurve"):
        ids = node.findall("./CurveId")
        curve_id = (ids[0].text or "").strip() if len(ids) == 1 else ""
        if curve_id and curve_id not in existing:
            existing[curve_id] = node
    for curve_id, node in override_by_id.items():
        prior = existing.get(curve_id)
        replacement = ET.fromstring(ET.tostring(node, encoding="utf-8"))
        if prior is None:
            base_entries.append(replacement)
        else:
            position = list(base_entries).index(prior)
            base_entries.remove(prior)
            base_entries.insert(position, replacement)
    return base, frozenset(override_by_id)
