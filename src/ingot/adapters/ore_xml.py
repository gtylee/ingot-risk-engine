"""Small XML and path readers shared by the ORE input adapters."""
from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
import xml.etree.ElementTree as ET

def _xml(path: Path) -> ET.Element:
    try:
        return ET.parse(path).getroot()
    except (OSError, ET.ParseError) as exc:
        raise ValueError(f"cannot read XML input {path}: {exc}") from exc

def _param(parent: ET.Element, name: str, default: str | None = None) -> str:
    node = parent.find(f"./Parameter[@name='{name}']")
    if node is None or node.text is None or not node.text.strip():
        if default is not None:
            return default
        raise ValueError(f"missing ORE parameter {name!r}")
    return node.text.strip()

def _single_text(parent: ET.Element, path: str, label: str) -> str:
    node = parent.find(path)
    if node is None or node.text is None or not node.text.strip():
        raise ValueError(f"missing {label}")
    return node.text.strip()

def _date_ore(value: str, label: str) -> date:
    for fmt in ("%Y%m%d", "%Y-%m-%d"):
        try:
            return datetime.strptime(value.strip(), fmt).date()
        except ValueError:
            pass
    raise ValueError(f"unsupported {label} date {value!r}")

def _resolve(root: Path, configured: str) -> Path:
    path = Path(configured)
    return (path if path.is_absolute() else root / path).resolve()

def _active(node: ET.Element) -> bool:
    value = _param(node, "active", "N").upper()
    if value not in {"Y", "N"}:
        raise ValueError(f"analytic active flag must be Y or N, got {value!r}")
    return value == "Y"
