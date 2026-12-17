"""Fresh-process entrypoint for ordinary requests with effective calendar changes."""
from __future__ import annotations


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(prog="ingot-calendar-worker", allow_abbrev=False)
    parser.add_argument("ore_xml", type=Path)
    parser.add_argument(
        "--scenario-backend", choices=("numpy", "torch-cpu"), default="numpy")
    args = parser.parse_args()

    from ingot.cli import _ordinary_run_inline
    raise SystemExit(_ordinary_run_inline(
        args.ore_xml, scenario_backend=args.scenario_backend, isolated_calendar=True))
