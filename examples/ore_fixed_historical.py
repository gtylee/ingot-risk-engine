"""Replay one real ORE historical window on a fixed-leg portfolio with an optional deliverable FX forward."""
from argparse import ArgumentParser
from datetime import date, datetime
import json
from pathlib import Path

from ingot.adapters.risk_inputs.ore_fixed_historical import run_fixed_historical


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("historical", type=Path)
    parser.add_argument("ordinary", type=Path)
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", required=True, type=date.fromisoformat)
    parser.add_argument("--available-at", required=True, type=datetime.fromisoformat)
    parser.add_argument("--cutoff", required=True, type=datetime.fromisoformat)
    args = parser.parse_args()
    print(json.dumps(run_fixed_historical(
        args.historical, args.ordinary, start=args.start, end=args.end,
        available_at=args.available_at, cutoff=args.cutoff), indent=2))


if __name__ == "__main__":
    main()
