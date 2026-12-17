"""Source-bound raw fixing cutoffs shared by validated exposure lanes."""
from __future__ import annotations

from datetime import date
from xml.etree import ElementTree as ET

from ingot.adapters.ore_fixing_selection import fixing_controls_from_setup, select_fixing_source
from ingot.domain.fixings import FixingSelection
from ingot.errors import UnsupportedInputError

_UNBOUND = object()


def _legacy_history(assembly, setup: ET.Element) -> dict[tuple[str, date], float]:
    """Legacy market views cannot use loaded as-of fixings in calibration."""
    imply_today, cutoff = fixing_controls_from_setup(setup)
    if cutoff is not None:
        raise UnsupportedInputError("legacy exposure does not support an explicit fixing cutoff")
    raw = select_fixing_source(
        assembly.source_files["fixingDataFile"], asof=None, imply_today=None, cutoff=None)
    if not imply_today and any(day == assembly.asof for _, day in raw.fixings):
        raise UnsupportedInputError(
            "exposure with loaded as-of fixings requires fixing-aware calibration")
    if not raw.source_is_unchanged():
        raise UnsupportedInputError("fixing source changed during legacy exposure loading")
    return {key: value for key, value in raw.fixings.items() if key[1] < assembly.asof}


def load_exposure_fixings(assembly) -> dict[tuple[str, date], float]:
    """Read bound history or apply the stricter legacy calibration contract."""
    assembly.assert_sources_unchanged()
    setup = ET.fromstring(assembly.entrypoint.read_bytes()).find("Setup")
    if setup is None:
        raise UnsupportedInputError("exposure fixing selection requires ORE Setup")
    runtime_cutoffs = setup.findall("./Parameter[@name='fixingCutOffDate']")
    if len(runtime_cutoffs) > 1 or any((node.text or "").strip() for node in runtime_cutoffs):
        raise UnsupportedInputError(
            "exposure runtime fixing cutoff (fixingCutOffDate) is separate and "
            "not represented by the source selection")
    selection = getattr(assembly, "fixing_selection", _UNBOUND)
    if selection is _UNBOUND:
        result = _legacy_history(assembly, setup)
    else:
        if not isinstance(selection, FixingSelection) or selection.asof != assembly.asof:
            raise UnsupportedInputError("exposure fixing selection differs from its bound source")
        if not selection.source_is_unchanged():
            raise UnsupportedInputError("fixing source changed after request binding")
        result = dict(selection.fixings)
    assembly.assert_sources_unchanged()
    return result
