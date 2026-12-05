"""Pinned XML, quote, and market-role contracts for CurveBuilding reports."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Mapping
from xml.etree import ElementTree as ET

from ingot.adapters.ore_market_selection import (
    MarketSelectionError,
    resolve_pricing_configuration,
)
from ingot.market_types import ResolvedMarketRole
from ingot.reports.ore_curves_request import UnsupportedCurvesReport
from ingot.adapters.report_inputs.curvebuilding_contracts import (
    CURVEBUILDING_CASES,
    ORE_SOURCE_COMMIT,
    _PINNED_CASES,
    _SHARED_INPUT_HASHES,
)

def _parameter(root: ET.Element, name: str) -> str:
    found = root.findall(f"./Setup/Parameter[@name='{name}']")
    if len(found) != 1 or not (found[0].text or "").strip():
        raise UnsupportedCurvesReport(f"original ORE Setup {name} is missing or ambiguous")
    return (found[0].text or "").strip()

def _raw_file(input_dir: Path, root: ET.Element, key: str) -> tuple[Path, bytes]:
    raw_path = input_dir / _parameter(root, key)
    if raw_path.is_symlink() or not raw_path.is_file():
        raise UnsupportedCurvesReport(f"original ORE {key} must be a regular raw input file")
    path = raw_path.resolve()
    return path, path.read_bytes()

def _check_hash(name: str, raw: bytes, expected: str) -> str:
    actual = sha256(raw).hexdigest()
    if actual != expected:
        raise UnsupportedCurvesReport(f"modified or unsupported CurveBuilding source: {name}")
    return actual

def _inflation_mappings(market_xml: bytes, configuration: str) -> Mapping[str, str]:
    try:
        root = ET.fromstring(market_xml)
    except ET.ParseError as exc:
        raise UnsupportedCurvesReport("invalid raw TodayMarket XML") from exc
    if root.tag != "TodaysMarket":
        raise UnsupportedCurvesReport("TodaysMarket root is required")

    def selected_id(config_id: str) -> str | None:
        found = [node for node in root.findall("./Configuration") if node.get("id", "default") == config_id]
        if len(found) > 1:
            raise UnsupportedCurvesReport(f"duplicate Configuration id={config_id!r}")
        if not found:
            return None
        values = [node for node in found[0] if node.tag == "ZeroInflationIndexCurvesId"]
        if len(values) > 1 or any(child.attrib for child in values):
            raise UnsupportedCurvesReport("ambiguous ZeroInflationIndexCurvesId")
        return (values[0].text or "").strip() if values else None

    default_id = selected_id("default") or "default"
    section_id = selected_id(configuration) or default_id
    sections = [
        node for node in root.findall("./ZeroInflationIndexCurves")
        if node.get("id", "default") == section_id
    ]
    if len(sections) > 1:
        raise UnsupportedCurvesReport(f"duplicate ZeroInflationIndexCurves id={section_id!r}")
    if not sections:
        return {}
    result = {}
    for node in sections[0]:
        if node.tag != "ZeroInflationIndexCurve" or set(node.attrib) != {"name"}:
            raise UnsupportedCurvesReport("unsupported zero-inflation curve mapping")
        key = node.get("name", "").strip()
        value = (node.text or "").strip()
        if not key or not value or key in result:
            raise UnsupportedCurvesReport("empty or duplicate zero-inflation curve mapping")
        result[key] = value
    return result

def _selected_columns(market_path: Path, market_xml: bytes, configuration: str) -> tuple[
    ResolvedMarketRole, tuple[tuple[str, str, str], ...]
]:
    try:
        market = resolve_pricing_configuration(market_path, configuration)
    except MarketSelectionError as exc:
        raise UnsupportedCurvesReport(f"raw pricing market selection failed: {exc}") from exc
    sections = (
        ("discount", "DiscountingCurves"),
        ("yield", "YieldCurves"),
        ("index", "IndexForwardingCurves"),
        ("inflation", "ZeroInflationIndexCurves"),
        ("credit", "DefaultCurves"),
    )
    result: list[tuple[str, str, str]] = []
    for role, section in sections:
        mapping = (
            _inflation_mappings(market_xml, configuration)
            if section == "ZeroInflationIndexCurves"
            else market.objects[section].values
        )
        result.extend((role, name, reference) for name, reference in sorted(mapping.items()))
    if not result:
        raise UnsupportedCurvesReport("selected configuration has no curves-report objects")
    if len({name for _, name, _ in result}) != len(result):
        raise UnsupportedCurvesReport("curves-report names are not unique")
    return market, tuple(result)

def _normal_form(node: ET.Element) -> tuple:
    return (
        node.tag,
        tuple(sorted(node.attrib.items())),
        (node.text or "").strip(),
        tuple(_normal_form(child) for child in node),
    )

def _curve_nodes(raw: bytes) -> Mapping[str, ET.Element]:
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise UnsupportedCurvesReport("invalid raw CurveConfiguration XML") from exc
    if root.tag != "CurveConfiguration":
        raise UnsupportedCurvesReport("CurveConfiguration root is required")
    nodes = root.findall("./YieldCurves/YieldCurve")
    result: dict[str, ET.Element] = {}
    for node in nodes:
        curve_id = (node.findtext("CurveId") or "").strip()
        if not curve_id or curve_id in result:
            raise UnsupportedCurvesReport("raw YieldCurve IDs are empty or duplicated")
        result[curve_id] = node
    return result

def _reference(reference: str) -> tuple[str, str] | None:
    parts = reference.split("/")
    if len(parts) != 3 or parts[0] != "Yield" or not parts[1] or not parts[2]:
        return None
    return parts[1], parts[2]
