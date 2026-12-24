"""Fail-closed guards for ORE Setup overrides without a source-owned consumer."""
from __future__ import annotations

from xml.etree import ElementTree as ET


def reject_unsupported_setup_overrides(root: ET.Element) -> None:
    """Reject active overrides that no selected Ingot route applies."""
    setup = root.find("Setup")
    if setup is None:
        return
    for name in ("curveConfigOverride", "conventionsOverride", "referenceDataOverride"):
        values = [node.text or "" for node in setup.findall(f"Parameter[@name='{name}']")]
        if len(values) > 1:
            raise ValueError(f"duplicate ORE Setup parameter: {name}")
        if values and values[0].strip():
            label = name.removesuffix("Override").lower()
            raise ValueError(
                f"unsupported ORE Setup parameter {name}: "
                f"the selected {label} override is not applied by Ingot")
