#!/usr/bin/env python3
"""Fail closed unless four unit-shard receipts prove exact suite coverage."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys


def validate(root: Path, shard_count: int, job_result: str) -> list[str]:
    errors: list[str] = []
    if job_result != "success":
        errors.append(f"matrix job result is {job_result!r}, expected 'success'")
    enumerated: list[str] = []
    module_names: list[str] = []
    commits: set[str] = set()
    expected_suite_tests: set[int] = set()
    expected_suite_modules: set[int] = set()
    expected_module_sets: set[tuple[str, ...]] = set()
    for index in range(shard_count):
        artifact = root / f"ingot-unit-shard-{index}"
        summary_path = artifact / "summary.json"
        enumeration_path = artifact / "enumeration.txt"
        if not summary_path.is_file():
            errors.append(f"shard {index}: missing summary receipt")
            continue
        if not enumeration_path.is_file():
            errors.append(f"shard {index}: missing collected-node enumeration")
            continue
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            errors.append(f"shard {index}: unreadable summary receipt: {error}")
            continue
        if summary.get("schema_version") != 1:
            errors.append(f"shard {index}: unsupported receipt schema")
        if summary.get("shard_index") != index or summary.get("shard_count") != shard_count:
            errors.append(f"shard {index}: receipt identity/count mismatch")
        if summary.get("native_enabled") is not False:
            errors.append(f"shard {index}: receipt does not prove native oracle disabled")
        if summary.get("source_commit"):
            commits.add(summary["source_commit"])
        expected_suite_tests.add(summary.get("suite_collected_tests"))
        expected_suite_modules.add(summary.get("suite_module_count"))
        suite_modules = summary.get("suite_modules")
        if not isinstance(suite_modules, list) or not all(isinstance(x, str) for x in suite_modules):
            errors.append(f"shard {index}: missing full suite module manifest")
        else:
            if len(suite_modules) != len(set(suite_modules)) \
                    or len(suite_modules) != summary.get("suite_module_count"):
                errors.append(f"shard {index}: invalid full suite module manifest")
            expected_module_sets.add(tuple(sorted(suite_modules)))
        nodes = enumeration_path.read_text(encoding="utf-8").splitlines()
        modules = summary.get("modules")
        if not isinstance(modules, list) or not modules:
            errors.append(f"shard {index}: missing module outcome records")
            continue
        recorded_modules = {row.get("module") for row in modules if isinstance(row, dict)}
        if len(recorded_modules) != len(modules):
            errors.append(f"shard {index}: duplicate or malformed module records")
        module_names.extend(name for name in recorded_modules if isinstance(name, str))
        if any(not isinstance(row, dict) or row.get("returncode") != 0 for row in modules):
            errors.append(f"shard {index}: one or more module runs failed")
        if summary.get("outcome_tests") != summary.get("collected_tests"):
            errors.append(f"shard {index}: pytest outcomes do not match collected tests")
        if len(nodes) != summary.get("collected_tests"):
            errors.append(f"shard {index}: enumeration count does not match collected tests")
        enumerated.extend(nodes)
        if recorded_modules != {node.split("::", 1)[0] for node in nodes}:
            errors.append(f"shard {index}: module records do not match enumerated test modules")
    if len(commits) != 1:
        errors.append(f"shards do not share one source commit ({len(commits)} found)")
    if len(expected_suite_tests) != 1 or None in expected_suite_tests:
        errors.append("shard receipts disagree on the full suite test count")
    if len(expected_suite_modules) != 1 or None in expected_suite_modules:
        errors.append("shard receipts disagree on the full suite module count")
    if len(expected_module_sets) != 1:
        errors.append("shard receipts disagree on the full suite module manifest")
    if len(enumerated) != len(set(enumerated)):
        errors.append("test node appears in more than one shard")
    if len(module_names) != len(set(module_names)):
        errors.append("test module appears in more than one shard")
    if expected_suite_tests and None not in expected_suite_tests \
            and len(enumerated) != next(iter(expected_suite_tests)):
        errors.append("combined shard enumerations do not cover the full collected suite")
    if expected_suite_modules and None not in expected_suite_modules \
            and len(module_names) != next(iter(expected_suite_modules)):
        errors.append("combined shard module records do not cover the full collected suite")
    if expected_module_sets and len(expected_module_sets) == 1 \
            and set(module_names) != set(next(iter(expected_module_sets))):
        errors.append("combined shard module records do not match the full suite manifest")
    return errors


def aggregate_summary(root: Path, shard_count: int) -> dict[str, object]:
    summaries = [
        json.loads((root / f"ingot-unit-shard-{index}" / "summary.json")
                   .read_text(encoding="utf-8"))
        for index in range(shard_count)
    ]
    outcomes: Counter[str] = Counter()
    module_seconds: dict[str, float] = {}
    for summary in summaries:
        outcomes.update(summary["outcomes"])
        module_seconds.update(summary["module_seconds"])
    return {
        "schema_version": 1,
        "source_commit": summaries[0]["source_commit"],
        "native_enabled": False,
        "shard_count": shard_count,
        "collected_tests": sum(summary["collected_tests"] for summary in summaries),
        "outcome_tests": sum(summary["outcome_tests"] for summary in summaries),
        "outcomes": dict(outcomes),
        "module_count": sum(summary["module_count"] for summary in summaries),
        "collection_seconds_total": round(
            sum(summary["collection_seconds"] for summary in summaries), 3),
        "critical_path_seconds": round(max(
            summary["collection_seconds"] + summary["suite_seconds"]
            for summary in summaries), 3),
        "workers_used_total": sum(summary["workers_used"] for summary in summaries),
        "module_seconds": module_seconds,
        "shards": [
            {
                "shard_index": summary["shard_index"],
                "collected_tests": summary["collected_tests"],
                "module_count": summary["module_count"],
                "collection_seconds": summary["collection_seconds"],
                "suite_seconds": summary["suite_seconds"],
                "workers_used": summary["workers_used"],
            }
            for summary in summaries
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_root", type=Path)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--job-result", required=True,
                        help="aggregated GitHub Actions matrix job result")
    args = parser.parse_args()
    errors = validate(args.artifact_root, args.shards, args.job_result)
    if errors:
        print("Unit shard aggregation failed closed:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1
    aggregate_path = args.artifact_root / "aggregate-summary.json"
    aggregate_path.write_text(
        json.dumps(aggregate_summary(args.artifact_root, args.shards),
                   indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Validated {args.shards} unit shards: every collected test node ran exactly once.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
