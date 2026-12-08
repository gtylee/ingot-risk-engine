"""Source-bound raw fixing cutoffs shared by validated exposure lanes."""
from __future__ import annotations

from datetime import date
from xml.etree import ElementTree as ET

from ingot.adapters.ore_swap_portfolio import parse_global_fixings
from ingot.errors import UnsupportedInputError


def load_exposure_fixings(assembly) -> dict[tuple[str,date],float]:
    """Apply the pinned native CSVLoader's source observation cutoff.

    With implyTodaysFixings=Y, the loader ignores a raw as-of date observation
    rather than loading it into today's index history. A loaded as-of fixing
    under N can affect yield and volatility bootstrap helpers, not just the
    payoff or scenario backfill. The selected exposure market's helper graph is
    not yet fixing-aware, so reject that configuration before calibration.
    Likewise an explicit cutoff can pre-load additional observations. Earlier
    observations are always retained.
    """
    assembly.assert_sources_unchanged()
    setup = ET.fromstring(assembly.entrypoint.read_bytes()).find("Setup")
    flags = setup.findall("./Parameter[@name='implyTodaysFixings']")
    cutoff = setup.findall("./Parameter[@name='fixingCutOffDate']")
    if len(flags)>1 or len(cutoff)>1 or any((row.text or "").strip() for row in cutoff):
        raise UnsupportedInputError("exposure has unsupported fixing cutoff or ambiguous loader flags")
    flag = (flags[0].text or "").strip() if flags else "N"
    true_values = {"Y", "YES", "TRUE", "True", "true", "1"}
    false_values = {"N", "NO", "FALSE", "False", "false", "0"}
    if flag not in true_values | false_values:
        raise UnsupportedInputError("unsupported implyTodaysFixings setting")
    observed = parse_global_fixings(assembly.source_files["fixingDataFile"].read_text())
    loaded_today = tuple(sorted(name for name, day in observed if day == assembly.asof))
    if flag in false_values and loaded_today:
        raise UnsupportedInputError(
            "exposure with loaded as-of fixings requires fixing-aware calibration; "
            "implyTodaysFixings=N is unsupported when today's raw observations are present")
    result = {key:value for key,value in observed.items() if key[1] < assembly.asof}
    assembly.assert_sources_unchanged()
    return result
