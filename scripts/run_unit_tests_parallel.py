#!/usr/bin/env python3
"""Run pytest modules in isolated, duration-balanced worker processes."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic
import tempfile
from typing import Any


THREAD_VARS = (
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
)
_OUTCOMES = re.compile(r"(\d+) (passed|failed|skipped|error|errors|xfailed|xpassed)")
_WARNING_COUNT = re.compile(r"(\d+) warnings?\b")
_SUMMARY_LINE = re.compile(
    r"^\s*(?:(?:\d+ (?:passed|failed|skipped|errors?|xfailed|xpassed|warnings?),?\s*)+)in\s+\d"
)
_DURATION = re.compile(
    r"^\s*([0-9]+(?:\.[0-9]+)?)s\s+(?:setup|call|teardown)\s+(tests/.+?\.py)::",
    re.MULTILINE,
)


def _environment(root: Path, temp_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.pop("INGOT_NATIVE_ORACLE", None)
    env["PYTHONPATH"] = os.pathsep.join(
        str(path) for path in (root / "src", root / "tests/unit/provenance")
    ) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTEST_ADDOPTS"] = ""
    for name in ("TMPDIR", "TMP", "TEMP"):
        env[name] = str(temp_root)
    for name in THREAD_VARS:
        env[name] = "1"
    return env


def _module_groups(stdout: str) -> dict[str, tuple[str, ...]]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for line in stdout.splitlines():
        node = line.strip()
        if "::" not in node:
            continue
        name = node.split("::", 1)[0]
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or not name.startswith("tests/"):
            raise ValueError(f"pytest returned an unsafe test path: {name!r}")
        grouped[path.as_posix()].append(node)
    return {name: tuple(nodes) for name, nodes in grouped.items()}


def _collect(root: Path, targets: list[str], output: Path) -> dict[str, tuple[str, ...]]:
    collect_temp = output / "collect-tmp"
    collect_temp.mkdir(parents=True)
    command = [sys.executable, "-m", "pytest", "--import-mode=importlib",
               "-p", "no:cacheprovider", "--collect-only", "-q", *targets]
    result = subprocess.run(command, cwd=root, env=_environment(root, collect_temp),
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (output / "collection.log").write_text(result.stdout, encoding="utf-8")
    if result.returncode:
        sys.stderr.write(result.stdout)
        raise RuntimeError(f"pytest collection failed with exit {result.returncode}")
    groups = _module_groups(result.stdout)
    if not groups:
        raise RuntimeError("pytest collected no test items")
    items = [node for nodes in groups.values() for node in nodes]
    (output / "enumeration.txt").write_text("\n".join(items) + "\n", encoding="utf-8")
    return groups


def _read_profile(path: Path | None) -> dict[str, float]:
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != 1 \
            or not isinstance(data.get("module_seconds"), dict):
        raise ValueError(f"unsupported module-duration profile: {path}")
    result: dict[str, float] = {}
    for name, seconds in data["module_seconds"].items():
        module = Path(name) if isinstance(name, str) else Path(".")
        if (not isinstance(name, str) or module.is_absolute() or ".." in module.parts
                or not name.startswith("tests/") or module.suffix != ".py"
                or isinstance(seconds, bool) or not isinstance(seconds, (int, float))
                or not math.isfinite(seconds) or seconds <= 0):
            raise ValueError(f"invalid module duration: {name!r}")
        result[name] = float(seconds)
    return result


def _module_order(groups: dict[str, tuple[str, ...]],
                  measured_seconds: dict[str, float]) -> list[str]:
    """Queue the longest measured files first; use node counts for new files."""
    return sorted(groups, key=lambda name: (
        -measured_seconds.get(name, float(len(groups[name]))),
        -len(groups[name]), name,
    ))


def _partition_modules(groups: dict[str, tuple[str, ...]],
                       measured_seconds: dict[str, float], count: int
                       ) -> list[list[str]]:
    """Assign whole modules once, using longest-processing-time-first bins."""
    if count < 1:
        raise ValueError("partition count must be positive")
    bins: list[list[str]] = [[] for _ in range(count)]
    weights = [0.0] * count
    for module in _module_order(groups, measured_seconds):
        target = min(range(count), key=lambda index: (weights[index], index))
        bins[target].append(module)
        weights[target] += measured_seconds.get(module, float(len(groups[module])))
    return bins


def _module_durations(text: str) -> dict[str, float]:
    totals: Counter[str] = Counter()
    event_counts: Counter[str] = Counter()
    for line in text.splitlines():
        match = _DURATION.match(line)
        if match:
            seconds, path = match.groups()
            totals[path] += float(seconds)
            event_counts[path] += 1
    # Pytest prints two decimals; estimate events reported as 0.00s at 0.0025s.
    return {
        path: (seconds if seconds > 0 else 0.0025 * event_counts[path])
        for path, seconds in totals.items()
    }


def _module_directory(output: Path, index: int, module: str) -> Path:
    token = hashlib.sha256(module.encode("utf-8")).hexdigest()[:12]
    return output / f"module-{index:03d}-{token}"


def _module_status(module_root: Path, data: dict[str, Any]) -> None:
    try:
        _atomic_json(module_root / "status.json", data)
    except OSError as error:
        print(f"could not record shard status for {module_root}: {error}", file=sys.stderr, flush=True)


def _heartbeat(module_root: Path, module: str, elapsed: float) -> None:
    phase_log = module_root / "phases.jsonl"
    try:
        # Ignore an incomplete last write if the worker is appending now.
        complete_lines = phase_log.read_bytes().rpartition(b"\n")[0]
        phase = json.loads(complete_lines.rsplit(b"\n", 1)[-1])
        age = max(0.0, monotonic() - phase["monotonic"])
        nodeid = json.dumps(phase["nodeid"], ensure_ascii=True)
        if phase["event"] == "started":
            progress = f"{nodeid} {phase['phase']} active for {age:.1f}s"
        else:
            progress = (f"{nodeid} {phase['phase']} finished {age:.1f}s ago "
                        f"({phase['outcome']}, {phase['duration_seconds']:.3f}s)")
    except (OSError, ValueError, TypeError, KeyError):
        progress = "no test phase available"
    print(f"running: {module}; {elapsed:.1f}s elapsed; {progress}", flush=True)


def _run_module(root: Path, output: Path, index: int, module: str,
                nodes: tuple[str, ...]) -> dict[str, Any]:
    module_root = _module_directory(output, index, module)
    module_root.mkdir(parents=True, exist_ok=False)
    temp_root = module_root / "tmp"
    temp_root.mkdir()
    basetemp = module_root / "pytest-tmp"
    log_path = module_root / "pytest.log"
    phase_log = module_root / "phases.jsonl"
    env = _environment(root, temp_root)
    env["INGOT_SHARD_PHASE_LOG"] = str(phase_log)
    command = [sys.executable, "-m", "pytest", "--import-mode=importlib",
               "-p", "no:cacheprovider", "-p", "scripts.unit_shard_progress",
               "-q", "--durations=0", "--durations-min=0",
               f"--basetemp={basetemp}", *nodes]
    details = {"module": module, "log": str(log_path), "phase_log": str(phase_log)}
    _module_status(module_root, {**details, "status": "running", "expected_tests": len(nodes)})
    started = monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
    wall_seconds = round(monotonic() - started, 3)
    text = log_path.read_text(encoding="utf-8", errors="replace")
    summary = next((line.strip() for line in reversed(text.splitlines())
                    if _SUMMARY_LINE.search(line)), "no pytest outcome summary")
    outcomes: Counter[str] = Counter()
    for count, name in _OUTCOMES.findall(summary):
        outcomes[name.rstrip("s")] += int(count)
    returncode = result.returncode
    outcome_count = sum(outcomes.values())
    warning_count = sum(int(count) for count in _WARNING_COUNT.findall(summary))
    if returncode == 0 and outcome_count != len(nodes):
        returncode = 2
    record = {
        **details,
        "status": "passed" if returncode == 0 else "failed",
        "expected_tests": len(nodes),
        "outcome_tests": outcome_count,
        "returncode": returncode,
        "pytest_returncode": result.returncode,
        "outcomes": dict(outcomes),
        "warning_count": warning_count,
        "wall_seconds": wall_seconds,
        "pytest_summary": summary,
        "module_seconds": wall_seconds,
        "test_phase_seconds": _module_durations(text).get(module, 0.0),
        "output_tail": text[-6000:] if returncode else "",
    }
    _module_status(module_root, record)
    return record


def _atomic_json(path: Path, data: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", default=["tests/unit"],
                        help="pytest paths to collect and shard (default: tests/unit)")
    parser.add_argument("--workers", "--shards", dest="workers", type=int,
                        default=min(24, os.cpu_count() or 1),
                        help="maximum isolated pytest processes (default: up to 24 logical CPUs)")
    parser.add_argument("--partition-count", type=int, default=1,
                        help="number of deterministic module partitions across independent runners")
    parser.add_argument("--partition-index", type=int, default=0,
                        help="zero-based partition index for this runner")
    parser.add_argument("--output-dir", type=Path,
                        help="new directory for module logs and isolated temporary files")
    parser.add_argument("--profile-in", type=Path,
                        help="module wall-time profile used for ordering and partition weights")
    parser.add_argument("--heartbeat-seconds", type=float, default=30,
                        help="interval for active-phase diagnostics (default: 30 seconds)")
    args = parser.parse_args()
    if not math.isfinite(args.heartbeat_seconds) or args.heartbeat_seconds <= 0:
        parser.error("heartbeat interval must be finite and positive")
    if not 1 <= args.workers <= 24:
        parser.error("--workers must be in 1..24")
    if args.partition_count < 1 or not 0 <= args.partition_index < args.partition_count:
        parser.error("partition index must be in 0..partition-count-1")

    root = Path(__file__).resolve().parents[1]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output = args.output_dir or Path(tempfile.gettempdir()) / f"ingot-unit-shards-{stamp}"
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    collection_started = monotonic()
    print(f"collecting tests (log={output / 'collection.log'})", flush=True)
    try:
        groups = _collect(root, args.paths, output)
        measured_seconds = _read_profile(args.profile_in)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
        print(f"test-shard setup failed: {error}", file=sys.stderr)
        return 2
    collection_seconds = round(monotonic() - collection_started, 3)
    partitions = _partition_modules(groups, measured_seconds, args.partition_count)
    modules = partitions[args.partition_index]
    if not modules:
        print(f"test-shard setup failed: partition {args.partition_index} is empty", file=sys.stderr)
        return 2
    nodes = [node for module in modules for node in groups[module]]
    (output / "enumeration.txt").write_text("\n".join(nodes) + "\n", encoding="utf-8")
    records: list[dict[str, Any]] = []
    suite_started = monotonic()
    worker_count = min(args.workers, len(modules))
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        pending: dict[Future[dict[str, Any]], tuple[int, str, float]] = {}
        position = 0
        next_heartbeat = monotonic() + args.heartbeat_seconds
        while position < len(modules) or pending:
            while position < len(modules) and len(pending) < worker_count:
                module = modules[position]
                launched = monotonic()
                future = pool.submit(_run_module, root, output, position + 1,
                                     module, groups[module])
                pending[future] = (position + 1, module, launched)
                position += 1
            completed, _ = wait(pending, return_when=FIRST_COMPLETED,
                                timeout=max(0.0, next_heartbeat - monotonic()))
            for future in completed:
                index, module, _ = pending.pop(future)
                try:
                    record = future.result()
                except Exception as error:
                    record = {
                        "module": module, "expected_tests": len(groups[module]),
                        "outcome_tests": 0, "returncode": 2, "outcomes": {},
                        "status": "failed", "pytest_returncode": None,
                        "warning_count": 0,
                        "wall_seconds": 0.0, "pytest_summary": "worker process failed",
                        "module_seconds": 0.0, "test_phase_seconds": 0.0,
                        "log": None, "output_tail": f"{type(error).__name__}: {error}",
                    }
                    _module_status(_module_directory(output, index, module), record)
                records.append(record)
                print(f"{record['module']}: {record['pytest_summary']}; "
                      f"{record['wall_seconds']:.3f}s wall; exit={record['returncode']}",
                      flush=True)
                if record["returncode"]:
                    print(record["output_tail"], file=sys.stderr, flush=True)
            now = monotonic()
            if now >= next_heartbeat:
                for index, module, started in pending.values():
                    _heartbeat(_module_directory(output, index, module), module, now - started)
                next_heartbeat = now + args.heartbeat_seconds
    suite_seconds = round(monotonic() - suite_started, 3)
    records.sort(key=lambda row: row["module"])
    aggregate: Counter[str] = Counter()
    module_seconds: dict[str, float] = {}
    module_test_counts: dict[str, int] = {}
    for record in records:
        aggregate.update(record["outcomes"])
        if record["module"] != "unknown":
            module_seconds[record["module"]] = float(record["module_seconds"])
            module_test_counts[record["module"]] = int(record["expected_tests"])
    total = sum(aggregate.values())
    source_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                                   capture_output=True, text=True, check=False).stdout.strip()
    git_status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"],
                                cwd=root, capture_output=True, text=True, check=False)
    dirty_paths = [line[3:] for line in git_status.stdout.splitlines() if len(line) > 3]
    report = {
        "schema_version": 1,
        "shard_index": args.partition_index,
        "shard_count": args.partition_count,
        "suite_module_count": len(groups),
        "suite_collected_tests": sum(len(nodes) for nodes in groups.values()),
        "suite_modules": sorted(groups),
        "source_commit": source_commit or None,
        "working_tree_dirty": bool(dirty_paths),
        "dirty_paths": dirty_paths,
        "paths": args.paths,
        "python": sys.version,
        "platform": f"{sys.platform}/{os.uname().machine}",
        "logical_cpu_count": os.cpu_count(),
        "collected_tests": sum(len(groups[module]) for module in modules),
        "outcome_tests": total,
        "outcomes": dict(aggregate),
        "warning_count": sum(int(row["warning_count"]) for row in records),
        "collection_seconds": collection_seconds,
        "suite_seconds": suite_seconds,
        "worker_limit": args.workers,
        "workers_used": worker_count,
        "thread_limits": {name: "1" for name in THREAD_VARS},
        "native_enabled": False,
        "module_count": len(modules),
        "module_seconds": module_seconds,
        "module_test_counts": module_test_counts,
        "modules": records,
    }
    _atomic_json(output / "summary.json", report)
    _atomic_json(output / "module-durations.json", {
        "schema_version": 1,
        "source_commit": source_commit or None,
        "working_tree_dirty": bool(dirty_paths),
        "dirty_paths": dirty_paths,
        "module_seconds": module_seconds,
    })
    print(f"collected={report['collected_tests']} outcomes={total} "
          f"results={dict(aggregate)} warning_count={report['warning_count']} collection={collection_seconds}s "
          f"suite={suite_seconds}s workers={worker_count}/{args.workers} "
          f"commit={source_commit or 'unknown'} logs={output}")
    if total != report["collected_tests"] or any(int(row["returncode"]) for row in records):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
