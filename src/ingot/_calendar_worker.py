"""Fresh-process entrypoint for ordinary requests with effective calendar changes."""
from __future__ import annotations

if __name__ == "__main__":
    import argparse
    from contextlib import nullcontext
    from pathlib import Path

    parser = argparse.ArgumentParser(prog="ingot-calendar-worker", allow_abbrev=False)
    parser.add_argument("ore_xml", type=Path)
    parser.add_argument(
        "--scenario-backend", choices=("numpy", "torch-cpu"), default="numpy")
    args = parser.parse_args()

    from ingot.cli import _ordinary_run_inline
    from ingot.adapters.exposure_calendar_guard import ISOLATED_EXPOSURE_CAPABILITIES
    from ingot.adapters.original_cli_reports import select_original_cli_capability
    from ingot.conventions.calendar_adjustments import _isolated_cli_calendar_worker

    scope = (_isolated_cli_calendar_worker()
             if select_original_cli_capability(args.ore_xml) in ISOLATED_EXPOSURE_CAPABILITIES else nullcontext())
    with scope:
        raise SystemExit(_ordinary_run_inline(
            args.ore_xml, scenario_backend=args.scenario_backend, isolated_calendar=True))
