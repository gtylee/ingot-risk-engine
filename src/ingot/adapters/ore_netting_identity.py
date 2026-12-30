"""Read the representable subset of ORE's compound netting-set identity."""
from __future__ import annotations

from xml.etree import ElementTree as ET

from ingot.errors import UnsupportedInputError


class UnsupportedNettingIdentityError(UnsupportedInputError):
    """A structured identity cannot be safely represented on a flat report axis."""


_FIELDS = {"NettingSetId", "AgreementType", "CallType", "InitialMarginType", "LegalEntityId"}


def ore_netting_id(
    node: ET.Element, *, required: bool = True,
    error: type[ValueError] = UnsupportedNettingIdentityError,
) -> str:
    """Select the nested identity when present, as ORE does.

    An ID-only structured key is equivalent to the legacy flat key. Report
    and cube axes currently use a string ID, so reject any non-empty
    optional identity field rather than merge distinct legal agreements.
    """
    nested = node.findall("./NettingSetDetails")
    if len(nested) > 1:
        raise error("duplicate NettingSetDetails")
    if nested:
        scope = nested[0]
        seen = set()
        for child in scope:
            if child.tag not in _FIELDS or child.tag in seen or child.attrib or len(child):
                raise error("invalid or duplicate NettingSetDetails identity field")
            seen.add(child.tag)
            if child.tag != "NettingSetId" and (child.text or "").strip():
                raise error(f"qualified NettingSetDetails {child.tag} is unsupported; cannot collapse the legal key")
        if scope.attrib or (scope.text or "").strip():
            raise error("invalid NettingSetDetails identity")
    else:
        scope = node
    ids = scope.findall("./NettingSetId")
    if len(ids) > 1 or any(item.attrib or len(item) for item in ids):
        raise error("invalid or duplicate NettingSetId")
    value = (ids[0].text or "").strip() if ids else ""
    if not value and (required or nested):
        raise error("NettingSetId must be present exactly once")
    return value


def ore_netting_definitions(
    root: ET.Element, *, error: type[ValueError] = UnsupportedInputError,
) -> dict[str, ET.Element]:
    """Index every supplied agreement by its effective, unqualified ID."""
    if root.tag != "NettingSetDefinitions":
        raise error("CSA XML root must be NettingSetDefinitions")
    result: dict[str, ET.Element] = {}
    for node in root.findall("./NettingSet"):
        name = ore_netting_id(node, error=error)
        if name in result:
            raise error(f"duplicate netting set {name}")
        result[name] = node
    return result
