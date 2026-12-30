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

def sensitivity_switch(node: ET.Element, name: str) -> bool:
    """Read OREApp's optional sensitivity switches from the original XML text."""
    from ingot.reports.ore_request import OreReportRequestError, parse_ore_boolean

    controls = node.findall(f"./Parameter[@name='{name}']")
    if len(controls) > 1 or any(len(control) for control in controls):
        raise OreReportRequestError(f"sensitivity {name} has duplicate or malformed controls")
    value = controls[0].text if controls else None
    # Keep token padding. ElementTree cannot distinguish blank text from
    # whitespace CDATA, which ORE treats differently; refuse ambiguous blanks.
    if not value:
        return False
    return parse_ore_boolean(value, f"sensitivity {name}")


def bind_sensitivity_switches(node: ET.Element, parameters: dict[str, str]) -> dict[str, str]:
    """Canonicalize only selected sensitivity controls in a newly read parameter map."""
    if node.tag == "Analytic" and node.get("type") == "sensitivity":
        enabled = sensitivity_switch(node, "active")
        parameters["active"] = "Y" if enabled else "N"
        if enabled and "parSensitivity" in parameters:
            parameters["parSensitivity"] = "Y" if sensitivity_switch(node, "parSensitivity") else "N"
    return parameters


def validate_selected_sensitivity_switches(root: ET.Element) -> None:
    """Reject invalid selected controls before any route can fall through."""
    for node in root.findall("./Analytics/Analytic[@type='sensitivity']"):
        if sensitivity_switch(node, "active"):
            sensitivity_switch(node, "parSensitivity")


def _active(node: ET.Element) -> bool:
    if node.get("type") == "sensitivity":
        return sensitivity_switch(node, "active")
    value = _param(node, "active", "N").upper()
    if value not in {"Y", "N"}:
        raise ValueError(f"analytic active flag must be Y or N, got {value!r}")
    return value == "Y"
