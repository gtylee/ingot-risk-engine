"""Resolve the bounded inactive MinimalSetup CSA input."""
from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.ore_netting_identity import ore_netting_id


class UnsupportedNettingRequest(ValueError):
    """A netting agreement outside the inactive zero-MPOR profile."""


def validate_supported_inactive_csa(path: Path) -> tuple[str, str, str]:
    """Validate the supported CSA shape and return its semantic key."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise UnsupportedNettingRequest("xva csaFile must resolve to a regular file")
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as exc:
        raise UnsupportedNettingRequest(
            "xva csaFile is not readable NettingSetDefinitions XML") from exc
    netting_sets = root.findall("./NettingSet")
    if root.tag != "NettingSetDefinitions" or len(netting_sets) != 1:
        raise UnsupportedNettingRequest("one MinimalSetup netting set is required")
    netting = netting_sets[0]
    netting_id = ore_netting_id(netting, error=UnsupportedNettingRequest)
    active = netting.findall("./ActiveCSAFlag")
    details = netting.findall("./CSADetails")
    if (netting_id != "CPTY_A"
            or len(active) != 1 or (active[0].text or "").strip().lower() != "false"
            or len(details) != 1):
        raise UnsupportedNettingRequest(
            "only the inactive CPTY_A MinimalSetup CSA is supported")
    mpor = details[0].findall("./MarginPeriodOfRisk")
    if len(mpor) != 1 or (mpor[0].text or "").strip() != "0W":
        raise UnsupportedNettingRequest("only zero-MPOR MinimalSetup XVA is supported")
    return "CPTY_A", "inactive", "0W"


__all__ = ["UnsupportedNettingRequest", "validate_supported_inactive_csa"]
