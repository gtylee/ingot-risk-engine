#!/usr/bin/env python3
"""Run the INGOT architecture gate and compare it with its exact baseline."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

from analysis import Finding, LIMIT_BYTES, scan

BASELINE_PATH = Path("scripts/architecture/baseline.json")


def _read_baseline(path: Path) -> dict[tuple[str, str, str], str]:
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("findings"), list):
        raise ValueError(f"invalid architecture baseline format: {path}")
    entries: dict[tuple[str, str, str], str] = {}
    for entry in data["findings"]:
        if not isinstance(entry, dict) or set(entry) != {"rule", "module", "subject", "reason"}:
            raise ValueError("baseline entries require exactly rule, module, subject, reason")
        if any(not isinstance(entry[key], str) for key in ("rule", "module", "subject", "reason")):
            raise ValueError("baseline fields must be strings")
        if not entry["reason"].strip():
            raise ValueError("baseline reason must be non-empty")
        if any("*" in entry[key] for key in ("rule", "module", "subject")):
            raise ValueError("wildcards are not allowed in the architecture baseline")
        key = entry["rule"], entry["module"], entry["subject"]
        if key in entries:
            raise ValueError(f"duplicate architecture baseline entry: {key}")
        entries[key] = entry["reason"]
    return entries


def evaluate(root: Path, baseline_path: Path) -> tuple[list[Finding], list[Finding], list[tuple[tuple[str, str, str], str]]]:
    findings = scan(root)
    baseline = _read_baseline(baseline_path)
    active = {finding.key for finding in findings}
    new = [finding for finding in findings if finding.key not in baseline]
    stale = [(key, reason) for key, reason in baseline.items() if key not in active]
    return findings, new, stale


def _report(findings: list[Finding], new: list[Finding], stale: list[tuple[tuple[str, str, str], str]],
            baseline: Path, verbose: bool, as_json: bool) -> None:
    if as_json:
        print(json.dumps({"status": "pass" if not new and not stale else "fail",
                          "counts": {"current": len(findings), "new": len(new), "stale_baseline": len(stale)},
                          "findings": [item.as_dict() for item in findings],
                          "new": [item.as_dict() for item in new],
                          "stale": [{"key": key, "reason": reason} for key, reason in stale]}, indent=2))
        return
    totals: dict[str, int] = defaultdict(int)
    additions: dict[str, int] = defaultdict(int)
    new_keys = {item.key for item in new}
    for item in findings:
        totals[item.rule] += 1
        if item.key in new_keys:
            additions[item.rule] += 1
    print(f"Architecture gate: {'PASS' if not new and not stale else 'FAIL'}")
    print(f"Current findings: {len(findings)} total, {len(new)} new, {len(stale)} stale baseline entries")
    print(f"Baseline: {baseline}")
    if totals:
        print("Counts by rule:")
        for rule in sorted(totals):
            suffix = f" ({additions[rule]} new)" if additions[rule] else ""
            print(f"  {rule}: {totals[rule]}{suffix}")
    if new:
        print("New findings:")
        for item in new:
            line = f":{item.line}" if item.line is not None else ""
            detail = f" — {item.detail}" if item.detail else ""
            print(f"  [{item.rule}] {item.module}{line}: {item.subject}{detail}")
    if stale:
        print("Stale baseline entries (remove them after integrating the fix):")
        for key, reason in stale:
            print(f"  [{key[0]}] {key[1]}: {key[2]} — {reason}")
    if verbose:
        print("Known baseline debt:")
        for item in findings:
            if item.key not in new_keys:
                line = f":{item.line}" if item.line is not None else ""
                print(f"  [{item.rule}] {item.module}{line}: {item.subject}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2],
                        help="repository root (defaults to this checkout)")
    parser.add_argument("--baseline", type=Path, default=None,
                        help="baseline JSON path (defaults to scripts/architecture/baseline.json under --root)")
    parser.add_argument("--verbose", action="store_true", help="list accepted baseline findings")
    parser.add_argument("--json", action="store_true", help="print machine-readable report")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.baseline is None:
        baseline = root / BASELINE_PATH
    else:
        supplied = args.baseline
        baseline = supplied.resolve() if supplied.is_absolute() else (root / supplied).resolve()
    try:
        findings, new, stale = evaluate(root, baseline)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"architecture gate error: {exc}", file=sys.stderr)
        return 2
    _report(findings, new, stale, baseline, args.verbose, args.json)
    return 1 if new or stale else 0


if __name__ == "__main__":
    raise SystemExit(main())
