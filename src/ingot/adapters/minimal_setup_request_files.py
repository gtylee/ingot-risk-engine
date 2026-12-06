"""Strict file, XML-parameter, and pricing-engine contract readers."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET


class UnsupportedMinimalSetupRequest(ValueError):
    """The request is valid ORE XML but outside this bounded implementation."""


def _parameters(root: ET.Element, path: str, label: str) -> dict[str, str]:
    nodes = root.findall(path)
    values: dict[str, str] = {}
    for node in nodes:
        name = (node.get("name") or "").strip()
        if (not name or name in values or list(node)
                or node.attrib != {"name": name}):
            raise UnsupportedMinimalSetupRequest(
                f"{label} contains an empty, duplicate, or nested Parameter")
        values[name] = (node.text or "").strip()
    return values


def _regular(path: Path, label: str) -> Path:
    if path.is_symlink() or not path.is_file():
        raise UnsupportedMinimalSetupRequest(f"{label} must resolve to a regular file")
    return path.resolve(strict=True)


def _referenced_file(root: Path, value: str, label: str) -> Path:
    if not value:
        raise UnsupportedMinimalSetupRequest(f"{label} is required")
    ref = Path(value)
    if ref.is_absolute():
        path = ref
    else:
        path = root / ref
    return _regular(path, label)


def _engine_contract(path: Path, label: str) -> str:
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as exc:
        raise UnsupportedMinimalSetupRequest(f"{label} is not readable PricingEngines XML") from exc
    if root.tag != "PricingEngines":
        raise UnsupportedMinimalSetupRequest(f"{label} must have PricingEngines root")
    swaps = root.findall("./Product[@type='Swap']")
    if len(swaps) != 1:
        raise UnsupportedMinimalSetupRequest(f"{label} must select one Swap engine")
    product = swaps[0]
    values = {}
    for child in product:
        if child.tag not in {"Model", "ModelParameters", "Engine", "EngineParameters"}:
            raise UnsupportedMinimalSetupRequest(f"unsupported Swap engine field in {label}")
        if child.tag in values:
            raise UnsupportedMinimalSetupRequest(f"duplicate Swap engine field in {label}")
        values[child.tag] = (child.text or "").strip()
        if list(child):
            raise UnsupportedMinimalSetupRequest(f"nested Swap engine fields are unsupported in {label}")
    if (values != {"Model": "DiscountedCashflows", "ModelParameters": "",
                   "Engine": "DiscountingSwapEngine", "EngineParameters": ""}):
        raise UnsupportedMinimalSetupRequest(
            f"unsupported Swap pricing engine in {label}; requires DiscountingSwapEngine")
    return sha256(path.read_bytes()).hexdigest()
