"""Source-bound raw fixing cutoffs shared by validated exposure lanes."""
from __future__ import annotations

from xml.etree import ElementTree as ET

from ingot.errors import UnsupportedInputError


def load_exposure_fixings(assembly) -> dict[tuple[str,date],float]:
    """Return applicable historical fixings from the assembly-bound selection."""
    assembly.assert_sources_unchanged()
    setup = ET.fromstring(assembly.entrypoint.read_bytes()).find("Setup")
    runtime_cutoffs = setup.findall("./Parameter[@name='fixingCutOffDate']")
    if len(runtime_cutoffs) > 1 or any((node.text or "").strip() for node in runtime_cutoffs):
        raise UnsupportedInputError(
            "exposure runtime fixingCutOffDate is separate and not represented by the source selection")
    selection = assembly.fixing_selection
    if selection.asof != assembly.asof:
        raise UnsupportedInputError("exposure fixing selection differs from its bound source")
    if not selection.source_is_unchanged():
        raise UnsupportedInputError("fixing source changed after request binding")
    result = dict(selection.fixings)
    assembly.assert_sources_unchanged()
    return result
