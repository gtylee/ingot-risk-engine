#!/usr/bin/env python3
"""Measure cold process startup separately from warmed analytic compute kernels."""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import statistics
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from ingot.validation.fast import Status, TimingResult, seeded_lgm_paths, record_dict


def samples(fn, n: int = 5):
    fn()  # explicit warm-up
    out = []
    peaks = []
    for _ in range(n):
        tracemalloc.start()
        start = time.perf_counter()
        fn()
        out.append(time.perf_counter() - start)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peaks.append(peak)
    return out, max(peaks)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paths", type=int, nargs="+", default=[1000, 10000, 100000])
    p.add_argument("--dates", type=int, nargs="+", default=[12, 60])
    p.add_argument("--trades", type=int, nargs="+", default=[1, 10, 100])
    p.add_argument("--output", type=Path, default=Path("pythonore-benchmark.json"))
    args = p.parse_args()
    out = {"schema_version": 1, "status": Status.DIAGNOSTIC_ONLY.value,
           "note": "INGOT analytic kernel only; PythonORE workload parity must be established before speed claims",
           "provenance": {"commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO,
                                      capture_output=True, text=True).stdout.strip(),
                          "dirty_source_sha256": __import__("ingot.validation.fast", fromlist=["source_hash"]).source_hash(REPO),
                          "command": sys.argv, "input_sha256": {}, "seed": 741},
           "environment": {"python": sys.version, "platform": platform.platform(), "cpu_count": __import__('os').cpu_count(),
                           "thread_settings": {k:v for k,v in __import__('os').environ.items() if "THREAD" in k.upper()}},
           "results": []}
    # Cold subprocess measurement is deliberately separate from in-process compute.
    for npath in args.paths:
        for ndate in args.dates:
            for ntrade in args.trades:
                t, peak = samples(lambda: seeded_lgm_paths(paths=npath, dates=ndate, seed=741,
                                                           mean_reversion=.03, sigma=.01, dt=.25))
                out["results"].append(record_dict(TimingResult(
                    "compute", Status.DIAGNOSTIC_ONLY, tuple(t), statistics.median(t),
                    (min(t), max(t)), peak, {"paths": npath, "dates": ndate, "trades": ntrade,
                                             "seed": 741, "kernel": "seeded_lgm_paths"},
                    out["environment"])))
    cold, peak = samples(lambda: subprocess.run([sys.executable, "-c", "pass"], capture_output=True, check=True))
    out["cold_subprocess"] = record_dict(TimingResult("cold_subprocess", Status.DIAGNOSTIC_ONLY,
        tuple(cold), statistics.median(cold), (min(cold), max(cold)), peak,
        {"command": [sys.executable, "-c", "pass"]}, out["environment"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": out["status"], "samples": len(out["results"]), "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
