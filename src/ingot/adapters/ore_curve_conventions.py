"""Shared strict source convention field resolution."""
from __future__ import annotations

import xml.etree.ElementTree as ET

from ingot.errors import UnsupportedInputError


def _source_bool(node: ET.Element, name: str, default: bool, label: str) -> bool:
    matches = node.findall(f"./{name}")
    if not matches:
        return default
    if len(matches) != 1:
        raise UnsupportedInputError(f"duplicate {label} boolean {name}")
    value = matches[0].text or ""
    normalized = value.strip().lower()
    if normalized in {"true", "yes", "1", "y"}:
        return True
    if normalized in {"false", "no", "0", "n"}:
        return False
    raise UnsupportedInputError(f"invalid {label} boolean {value!r}")


def _source_required(node: ET.Element, name: str, identifier: str) -> str:
    value = _source_optional(node, name, identifier)
    if not value:
        raise UnsupportedInputError(f"convention {identifier!r} requires explicit {name}")
    return value


def _source_convention(root: ET.Element, tag: str, identifier: str) -> ET.Element:
    matches = [node for node in root.findall(f"./{tag}")
               if (node.findtext("./Id") or "").strip() == identifier]
    if len(matches) != 1:
        raise UnsupportedInputError(
            f"selected {tag} convention {identifier!r} is missing or duplicated")
    return matches[0]


def _source_optional(node: ET.Element, name: str, identifier: str) -> str | None:
    matches = node.findall(f"./{name}")
    if len(matches) > 1:
        raise UnsupportedInputError(f"convention {identifier!r} has duplicate {name}")
    return ((matches[0].text or "").strip() or None) if matches else None
