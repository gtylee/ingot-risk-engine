"""Source XML field validation for the bounded equity calibration lane."""
from __future__ import annotations

from xml.etree import ElementTree as ET


def unique_node(root: ET.Element, path: str) -> ET.Element | None:
    nodes = root.findall(path)
    if len(nodes) > 1:
        raise ValueError(f"ambiguous equity source XML field {path}")
    return nodes[0] if nodes else None


def optional_text(root: ET.Element, path: str, *, default: str = "") -> str:
    node = unique_node(root, path)
    if node is None:
        return default
    if node.attrib or len(node):
        raise ValueError(f"equity source field {path} must be text")
    return (node.text or "").strip()


def source_boolean(value: str, label: str) -> bool:
    flag = value.casefold()
    if flag in {"true", "yes", "y", "1"}:
        return True
    if flag in {"false", "no", "n", "0"}:
        return False
    raise ValueError(f"unknown boolean for {label}: {value!r}")
