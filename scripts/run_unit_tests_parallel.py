#!/usr/bin/env python3
"""Run unit-test files in isolated pytest subprocesses without xdist."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic
import tempfile


_OUTCOMES = re.compile(r"(\d+) (passed|failed|skipped|error|errors|xfailed|xpassed)")


def _environment(root: Path, temp_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.pop("INGOT_NATIVE_ORACLE", None)
    env["PYTHONPATH"] = os.pathsep.join(
        str(path) for path in (root / "src", root / "tests/unit/provenance")
    ) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTEST_ADDOPTS"] = ""
    for name in ("TMPDIR", "TMP", "TEMP"):
        env[name] = str(temp_root)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    return env


def _collect(root: Path, targets: list[str], output: Path) -> list[str]:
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
    items = [line.strip() for line in result.stdout.splitlines()
             if line.startswith("tests/") and "::" in line]
    if not items:
        raise RuntimeError("pytest collected no test items")
    (output / "enumeration.txt").write_text("\n".join(items) + "\n", encoding="utf-8")
    return items


def _partition(items: list[str], shard_count: int) -> list[list[str]]:
    counts = Counter(item.split("::", 1)[0] for item in items)
    paths = list(counts)
    shards: list[list[str]] = [[] for _ in range(min(shard_count, len(paths)))]
    loads = [0] * len(shards)
    for path in sorted(paths, key=lambda value: (-counts[value], value)):
        index = min(range(len(shards)), key=lambda value: (loads[value], value))
        shards[index].append(path)
        loads[index] += counts[path]
    rank = {path: index for index, path in enumerate(paths)}
    return [sorted(shard, key=rank.__getitem__) for shard in shards]


def _run_shard(root: Path, output: Path, index: int, paths: list[str],
               expected: int) -> dict[str, object]:
    shard_root = output / f"shard-{index:02d}"
    temp_root = shard_root / "tmp"
    temp_root.mkdir(parents=True)
    basetemp = shard_root / "pytest-tmp"
    log_path = shard_root / "pytest.log"
    command = [sys.executable, "-m", "pytest", "--import-mode=importlib",
               "-p", "no:cacheprovider", "-q", f"--basetemp={basetemp}", *paths]
    started = monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=root, env=_environment(root, temp_root),
                                stdout=log, stderr=subprocess.STDOUT)
    text = log_path.read_text(encoding="utf-8", errors="replace")
    summary = next((line.strip() for line in reversed(text.splitlines())
                    if _OUTCOMES.search(line)), "no pytest outcome summary")
    outcomes: Counter[str] = Counter()
    for count, name in _OUTCOMES.findall(summary):
        outcomes[name.rstrip("s")] += int(count)
    return {
        "shard": index,
        "returncode": result.returncode,
        "expected_tests": expected,
        "outcomes": dict(outcomes),
        "seconds": round(monotonic() - started, 2),
        "summary": summary,
        "log": str(log_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", default=["tests/unit"],
                        help="pytest paths to collect and shard (default: tests/unit)")
    parser.add_argument("--shards", type=int, default=6,
                        help="maximum number of isolated pytest processes (default: 6)")
    parser.add_argument("--output-dir", type=Path,
                        help="new directory for logs and isolated temporary files")
    args = parser.parse_args()
    if args.shards < 1:
        parser.error("--shards must be positive")

    root = Path(__file__).resolve().parents[1]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output = args.output_dir or Path(tempfile.gettempdir()) / f"ingot-unit-shards-{stamp}"
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    items = _collect(root, args.paths, output)
    assignments = _partition(items, args.shards)
    counts = Counter(item.split("::", 1)[0] for item in items)
    jobs = [(i, paths, sum(counts[path] for path in paths))
            for i, paths in enumerate(assignments, start=1)]

    results = []
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [pool.submit(_run_shard, root, output, i, paths, expected)
                   for i, paths, expected in jobs]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f"shard {result['shard']}: exit={result['returncode']}; "
                  f"{result['summary']}; {result['seconds']}s")

    results.sort(key=lambda item: int(item["shard"]))
    aggregate: Counter[str] = Counter()
    for result in results:
        aggregate.update(result["outcomes"])
    total = sum(aggregate.values())
    report = {"collected_tests": len(items), "outcome_tests": total,
              "outcomes": dict(aggregate), "shards": results}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n",
                                         encoding="utf-8")
    print(f"collected={len(items)} outcomes={total} "
          f"results={dict(aggregate)} logs={output}")
    if total != len(items) or any(int(row["returncode"]) for row in results):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
