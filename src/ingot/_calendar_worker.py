"""Fresh-process entrypoint for ordinary requests with effective calendar changes."""
from __future__ import annotations

if __name__ == "__main__":
    import argparse
    from contextlib import nullcontext
    from pathlib import Path
    from xml.etree import ElementTree as ET

    parser = argparse.ArgumentParser(prog="ingot-calendar-worker", allow_abbrev=False)
    parser.add_argument("ore_xml", type=Path)
    parser.add_argument(
        "--scenario-backend", choices=("numpy", "torch-cpu"), default="numpy")
    parser.add_argument("--working-directory", type=Path)
    args = parser.parse_args()

    from ingot.cli import _ordinary_run_inline, _error
    from ingot.adapters.ore_run_paths import OreRunPaths
    from ingot.adapters.exposure_calendar_guard import ISOLATED_EXPOSURE_CAPABILITIES
    from ingot.adapters.original_cli_reports import select_original_cli_capability
    from ingot.conventions.calendar_adjustments import _isolated_cli_calendar_worker

    try:
        root = ET.parse(args.ore_xml).getroot()
        paths = OreRunPaths.bind(args.ore_xml, root, working_directory=args.working_directory)
        paths.publication_directory()
        capability = select_original_cli_capability(args.ore_xml, root=root, paths=paths)
        scope = (_isolated_cli_calendar_worker()
                 if capability in ISOLATED_EXPOSURE_CAPABILITIES else nullcontext())
        with scope:
            status = _ordinary_run_inline(
                args.ore_xml, scenario_backend=args.scenario_backend,
                isolated_calendar=True, root=root, paths=paths)
    except Exception as exc:
        status = _error(str(exc))
    raise SystemExit(status)
