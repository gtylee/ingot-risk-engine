"""Choose whether the ordinary CLI needs a fresh calendar worker."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys
from xml.etree import ElementTree as ET

from ingot.adapters.ore_run_paths import OreRunPaths
from ingot.adapters.source_binding import BoundSourceFile, bind_source_file
from ingot.conventions.calendar_adjustments import CalendarAdjustment, applied_calendar_adjustments
from ingot.conventions.ore_calendar_aliases import resolve_exact_ore_primitive_calendar
from ingot.errors import UnsupportedInputError


@dataclass(frozen=True, slots=True)
class OrdinaryCalendarInput:
    """The calendar directive selected by the generic ordinary request."""

    entrypoint: BoundSourceFile
    path: Path
    source: BoundSourceFile
    adjustments: tuple[CalendarAdjustment, ...]

    def scope(self):
        return applied_calendar_adjustments(
            self.adjustments, calendar_resolver=resolve_exact_ore_primitive_calendar,
            require_pristine=True,
        )

    def assert_sources_unchanged(self) -> None:
        if (bind_source_file(self.entrypoint.path, "ordinary ORE entrypoint") != self.entrypoint
                or bind_source_file(self.path, "ordinary calendarAdjustment") != self.source):
            raise UnsupportedInputError("ordinary calendarAdjustment source changed during valuation")


def bind_ordinary_calendar(ore_xml: Path, root: ET.Element, *, paths: OreRunPaths | None = None) -> OrdinaryCalendarInput | None:
    """Resolve a generic ordinary directive before any QuantLib object is built."""
    selectors = root.findall("./Setup/Parameter[@name='calendarAdjustment']")
    if not selectors:
        return None
    if len(selectors) != 1 or len(selectors[0]) or set(selectors[0].attrib) != {"name"}:
        raise UnsupportedInputError("ordinary calendarAdjustment must be one scalar Setup parameter")
    name = (selectors[0].text or "").strip()
    if not name:
        return None
    from ingot.adapters.ore_calendar_adjustments import parse_calendar_adjustments

    entrypoint = bind_source_file(ore_xml, "ordinary ORE entrypoint")
    if ET.tostring(ET.fromstring(entrypoint.contents)) != ET.tostring(root):
        raise UnsupportedInputError("ordinary ORE entrypoint changed before calendarAdjustment binding")
    input_dir = (paths or OreRunPaths.bind(entrypoint.path, root)).input_dir
    path = input_dir / name
    if Path(name).is_absolute() or not path.resolve().is_relative_to(input_dir):
        raise UnsupportedInputError("ordinary calendarAdjustment must stay inside configured inputPath")
    source = bind_source_file(path, "ordinary calendarAdjustment")
    adjustments = parse_calendar_adjustments(
        source.contents, strict_iso_dates=True, exact_native_names=True,
    )
    return OrdinaryCalendarInput(entrypoint, path, source, adjustments)


def launch_if_needed(ore_xml: Path, scenario_backend: str, *, root: ET.Element | None = None,
                     paths: OreRunPaths | None = None) -> int | None:
    """Route supported calendar-adjusted requests to a fresh process."""
    if root is None:
        try:
            root = ET.parse(ore_xml).getroot()
        except (OSError, ET.ParseError):
            return None
    if not any((node.text or "").strip() for node in
               root.findall("./Setup/Parameter[@name='calendarAdjustment']")):
        return None
    from ingot.adapters.ore_swap_request import requires_fixing_aware_swap_contract

    if not requires_fixing_aware_swap_contract(ore_xml, root=root, paths=paths):
        from ingot.adapters.exposure_calendar_guard import ISOLATED_EXPOSURE_CAPABILITIES, needs_exposure_calendar_worker
        from ingot.adapters.original_cli_reports import select_original_cli_capability

        capability = select_original_cli_capability(ore_xml, root=root, **({"paths": paths} if paths else {}))
        if capability is not None and (
                capability not in ISOLATED_EXPOSURE_CAPABILITIES or not needs_exposure_calendar_worker(ore_xml.resolve(), paths=paths)):
            return None
    return subprocess.run([
        sys.executable, "-m", "ingot._calendar_worker", str(ore_xml),
        "--scenario-backend", scenario_backend,
        *(("--working-directory", str(paths.launch_dir)) if paths else ()),
    ], check=False).returncode
