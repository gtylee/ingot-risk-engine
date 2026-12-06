"""Command line entry point for the strict ORE-file-compatible runner.

The CLI is intentionally thin: it translates a path into one engine call,
prints a concise success line, and converts request failures into a nonzero
exit status with the error on stderr.
"""
import argparse
import sys
from pathlib import Path

from ingot.engine import (EngineCapabilityStatus, dispatch_ore_capability, run)


def main(argv: list[str] | None = None) -> int:
    """Run the configured request and return shell status ``0`` or ``2``."""
    parser = argparse.ArgumentParser(prog="ingot", description="Price the supported subset of an ORE XML request")
    parser.add_argument("ore_xml", type=Path, help="path to ore.xml")
    parser.add_argument("--minimal-setup-compatibility", action="store_true",
                        help="run the pinned original 1000-path MinimalSetup diagnostic")
    parser.add_argument("--pinned-input", type=Path,
                        help="companion source checkout Input for MinimalSetup compatibility")
    parser.add_argument("--diagnostic-output", type=Path,
                        help="separate output folder for compatibility diagnostics")
    args = parser.parse_args(argv)
    try:
        if args.minimal_setup_compatibility:
            if args.pinned_input is None or args.diagnostic_output is None:
                raise ValueError("compatibility mode requires --pinned-input and --diagnostic-output")
            from ingot.adapters.minimal_setup_compat_cli import run_minimal_setup_compatibility_cli
            manifest = run_minimal_setup_compatibility_cli(
                args.ore_xml,args.pinned_input,args.diagnostic_output)
            print(f"Computed {manifest['path_count']} MinimalSetup compatibility paths; "
                  "wrote labelled diagnostic reports.")
            return 0
        if args.pinned_input is not None or args.diagnostic_output is not None:
            raise ValueError("--pinned-input and --diagnostic-output require compatibility mode")
        dispatch = dispatch_ore_capability(args.ore_xml)
        if dispatch.status is EngineCapabilityStatus.INVALID_SUPPORTED:
            raise ValueError(dispatch.error or "invalid supported ORE request")
        if dispatch.status is EngineCapabilityStatus.RESOLVED:
            from ingot.adapters.minimal_setup_original_cli import run_original_minimal_setup_cli
            manifest=run_original_minimal_setup_cli(
                args.ore_xml, request=dispatch.request)
            if manifest.get("ordinary_request_complete") is True:
                print(f"Priced requested deterministic MinimalSetup analytics; wrote outputs to {manifest.get('output_path', 'configured outputPath')}.")
                return 0
            blocked=", ".join(name for name,_ in manifest["blocked_analytics"])
            unavailable=", ".join(name for name,_ in manifest["unavailable_report_details"])
            remaining="; ".join(value for value in (blocked,unavailable) if value)
            print("Computed MinimalSetup bounded diagnostics; the original request "
                  f"remains incomplete ({remaining}).",file=sys.stderr)
            return 2
        result = run(args.ore_xml)
    except Exception as exc:
        print(f"ingot: {exc}", file=sys.stderr)
        return 2
    print(f"Priced {len(result.trades)} trade(s); wrote requested reports.")
    return 0
