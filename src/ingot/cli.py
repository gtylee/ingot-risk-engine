"""Command line entry point for the strict ORE-file-compatible runner.

The CLI is intentionally thin: it translates a path into one engine call,
prints a concise success line, and converts request failures into a nonzero
exit status with the error on stderr.
"""
import argparse
import sys
from pathlib import Path

from ingot.engine import run


def main(argv: list[str] | None = None) -> int:
    """Run the configured request and return shell status ``0`` or ``2``."""
    parser = argparse.ArgumentParser(prog="ingot", description="Price the supported subset of an ORE XML request")
    parser.add_argument("ore_xml", type=Path, help="path to ore.xml")
    args = parser.parse_args(argv)
    try:
        result = run(args.ore_xml)
    except Exception as exc:
        print(f"ingot: {exc}", file=sys.stderr)
        return 2
    print(f"Priced {len(result.trades)} trade(s); wrote requested reports.")
    return 0
