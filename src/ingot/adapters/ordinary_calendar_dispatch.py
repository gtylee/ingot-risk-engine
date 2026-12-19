"""Choose whether the ordinary CLI needs a fresh calendar worker."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from xml.etree import ElementTree as ET


def launch_if_needed(ore_xml: Path, scenario_backend: str) -> int | None:
    """Route supported calendar-adjusted requests to a fresh process."""
    try:
        root = ET.parse(ore_xml).getroot()
    except (OSError, ET.ParseError):
        return None
    if not any((node.text or "").strip() for node in
               root.findall("./Setup/Parameter[@name='calendarAdjustment']")):
        return None
    from ingot.adapters.ore_swap_request import requires_fixing_aware_swap_contract

    if not requires_fixing_aware_swap_contract(ore_xml):
        from ingot.adapters.exposure_calendar_guard import LINEAR_EXPOSURE, needs_exposure_calendar_worker
        from ingot.adapters.original_cli_reports import select_original_cli_capability

        if (select_original_cli_capability(ore_xml) != LINEAR_EXPOSURE
                or not needs_exposure_calendar_worker(ore_xml.resolve())):
            return None
    return subprocess.run([
        sys.executable, "-m", "ingot._calendar_worker", str(ore_xml),
        "--scenario-backend", scenario_backend,
    ], check=False).returncode
