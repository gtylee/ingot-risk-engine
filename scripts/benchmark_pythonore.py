#!/usr/bin/env python3
"""Compare matched INGOT and pinned PythonORE LGM scenario workloads.

No native ORE executable is invoked. Compute timings are withheld unless state,
numeraire, and pathwise bond-price checks pass for every selected workload.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import date, timedelta
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CURRENT_PYTHONORE = Path("/private/tmp/pythonore-79525e96")
CURRENT_PIN = "79525e96ba022b4a15893132bcf72ef634cf1c9d"
DEFAULT_WORKLOADS = ((1000, 12, 1), (10000, 60, 10), (100000, 60, 1), (1000, 60, 100))
ALPHA_TIMES = (2.5, 7.0)
ALPHA_VALUES = (0.20, 0.15, 0.10)
KAPPA_TIMES = (5.0,)
KAPPA_VALUES = (0.03, 0.01)
SCALING = 1.10
FLAT_RATE = 0.03
SEED = 424242
ATOL = 1.0e-12
RTOL = 1.0e-10


def run(command: list[str], env: dict[str, str], *, cwd: Path = REPO) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, check=True)


def source_hash(root: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    files = sorted(p for p in root.rglob("*.py") if p.is_file() and "__pycache__" not in p.parts)
    for path in files:
        h.update(path.relative_to(root).as_posix().encode())
        h.update(b"\0")
        h.update(path.read_bytes())
    return h.hexdigest(), len(files)


def selected_source_hash() -> str:
    h = hashlib.sha256()
    paths = ("scripts/benchmark_pythonore.py", "src/ingot/simulation/__init__.py",
             "src/ingot/validation/fast/core.py")
    for name in paths:
        h.update(name.encode())
        h.update(b"\0")
        h.update((REPO / name).read_bytes())
    return h.hexdigest()


def git_probe(root: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else ""


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _worker_compute(engine: str, paths: int, dates: int, trades: int):
    import numpy as np

    times = np.linspace(0.0, 10.0, dates, dtype=float)
    maturities = [[float(t + 1.0 + 0.01 * trade) for trade in range(trades)] for t in times[1:]]
    curve_rate = FLAT_RATE

    if engine == "ingot":
        from ingot.simulation import (DiscountCurve, LGM1F, LGMParams, MultiCcyLgmParams,
                                      SimulationConfig, SimulationGrid, simulate)

        class FlatCurve:
            def discount(self, t: float) -> float:
                return float(np.exp(-curve_rate * t))

            def instantaneous_forward(self, t: float) -> float:
                return curve_rate

        ir_params = LGMParams(ALPHA_TIMES, ALPHA_VALUES, KAPPA_TIMES, KAPPA_VALUES,
                              scaling=SCALING)
        params = MultiCcyLgmParams({"EUR": ir_params}, {}, ((1.0,),))
        model = LGM1F(ir_params)
        curve = FlatCurve()
        grid = SimulationGrid(
            tuple(date(2025, 1, 1) + timedelta(days=round(float(t) * 365)) for t in times),
            tuple(float(t) for t in times),
        )
        config = SimulationConfig(paths, SEED, "EUR", "EUR", "LGM", rng="PCG64")

        def compute():
            scenario = simulate(params, {"EUR": curve}, {}, grid, config)
            state = scenario.rate_states["EUR"]
            numeraires = scenario.numeraires["EUR"]
            bond_prices = np.empty((dates - 1, trades, paths), dtype=float)
            for row, t in enumerate(times[1:], start=1):
                xt = state[row]
                for trade, maturity in enumerate(maturities[row - 1]):
                    bond_prices[row - 1, trade] = model.conditional_bond(float(t), maturity, xt, curve)
            return state, numeraires, bond_prices

    elif engine == "pythonore":
        from pythonore.compute.lgm import LGM1F, LGMParams, simulate_lgm_measure

        params = LGMParams.from_spec(
            alpha=(ALPHA_TIMES, ALPHA_VALUES), kappa=(KAPPA_TIMES, KAPPA_VALUES),
            scaling=SCALING,
        )
        model = LGM1F(params)

        def compute():
            states = simulate_lgm_measure(model, times, paths,
                                          rng=np.random.Generator(np.random.PCG64(SEED)))
            numeraires = np.vstack([
                model.numeraire_lgm(float(t), states[i], float(np.exp(-curve_rate * t)))
                for i, t in enumerate(times)
            ])
            bond_prices = np.empty((dates - 1, trades, paths), dtype=float)
            for row, t in enumerate(times[1:], start=1):
                xt = states[row]
                p0t = float(np.exp(-curve_rate * float(t)))
                for trade, maturity in enumerate(maturities[row - 1]):
                    bond_prices[row - 1, trade] = model.discount_bond(
                        float(t), maturity, xt, p0t, float(np.exp(-curve_rate * maturity))
                    )
            return states, numeraires, bond_prices

    else:
        raise ValueError(f"unknown worker engine: {engine}")

    return compute


def worker(args: argparse.Namespace) -> int:
    import numpy as np
    import resource
    import tracemalloc

    compute = _worker_compute(args.worker_engine, args.paths, args.dates, args.trades)
    compute()  # one unreported warm-up
    samples, peaks = [], []
    result_arrays = None
    for _ in range(5):
        tracemalloc.start()
        start = time.perf_counter()
        result_arrays = compute()
        samples.append(time.perf_counter() - start)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peaks.append(peak)
    assert result_arrays is not None
    state, numeraires, bond_prices = result_arrays
    args.worker_output.mkdir(parents=True, exist_ok=True)
    np.save(args.worker_output / "states.npy", state)
    np.save(args.worker_output / "numeraires.npy", numeraires)
    np.save(args.worker_output / "bond_prices.npy", bond_prices)
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    rss_bytes = rss if sys.platform == "darwin" else rss * 1024
    payload = {
        "engine": args.worker_engine,
        "workload": {"paths": args.paths, "dates_including_t0": args.dates, "trades": args.trades},
        "compute_seconds": samples,
        "python_tracemalloc_peak_bytes": max(peaks),
        "process_peak_rss_bytes": rss_bytes,
        "process_peak_rss_mechanism": "resource.getrusage(RUSAGE_SELF).ru_maxrss; includes interpreter and all prior work in this worker",
        "output": str(args.worker_output),
        "output_sha256": {name: file_hash(args.worker_output / f"{name}.npy")
                          for name in ("states", "numeraires", "bond_prices")},
        "array_shapes": {"states": list(state.shape), "numeraires": list(numeraires.shape),
                         "bond_prices": list(bond_prices.shape)},
    }
    args.worker_result.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return 0


def probe(args: argparse.Namespace) -> int:
    if args.probe_engine == "ingot":
        from ingot.simulation import LGM1F  # noqa: F401
    else:
        from pythonore.compute.lgm import LGM1F  # noqa: F401
    print("imported")
    return 0


def _compare_outputs(ingot_path: Path, pythonore_path: Path) -> dict[str, object]:
    import numpy as np

    comparisons = {}
    for name in ("states", "numeraires", "bond_prices"):
        left = np.load(ingot_path / f"{name}.npy", mmap_mode="r")
        right = np.load(pythonore_path / f"{name}.npy", mmap_mode="r")
        if left.shape != right.shape:
            comparisons[name] = {"status": "FAIL", "shape_ingot": left.shape,
                                 "shape_pythonore": right.shape}
            continue
        max_abs, max_ratio, passed = 0.0, 0.0, True
        for row in range(left.shape[0]):
            diff = np.abs(left[row] - right[row])
            allowed = ATOL + RTOL * np.abs(right[row])
            if diff.size:
                max_abs = max(max_abs, float(np.max(diff)))
                max_ratio = max(max_ratio, float(np.max(diff / np.maximum(allowed, np.finfo(float).tiny))))
                passed = passed and bool(np.all(diff <= allowed))
        comparisons[name] = {
            "status": "PASS" if passed else "FAIL",
            "shape": list(left.shape),
            "max_absolute_error": max_abs,
            "max_error_over_tolerance": max_ratio,
            "atol": ATOL,
            "rtol": RTOL,
            "comparison": "all pathwise entries, matched PCG64 seed/order/grid",
        }
    return comparisons


def _cold_probe(python: Path, script: Path, engine: str, env: dict[str, str]) -> dict[str, object]:
    command = [str(python), str(script), "--probe-only", "--probe-engine", engine]
    samples = []
    subprocess.run(command, cwd=REPO, env=env, capture_output=True, text=True, check=True)  # warm-up process
    for _ in range(5):
        start = time.perf_counter()
        subprocess.run(command, cwd=REPO, env=env, capture_output=True, text=True, check=True)
        samples.append(time.perf_counter() - start)
    return {"command": command, "warmup_processes": 1, "samples_seconds": samples,
            "median_seconds": statistics.median(samples),
            "range_seconds": [min(samples), max(samples)]}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pythonore-root", type=Path, default=CURRENT_PYTHONORE)
    p.add_argument("--pythonore-python", default="/private/tmp/pythonore-venv/bin/python")
    p.add_argument("--output", type=Path, default=Path("pythonore-benchmark.json"))
    p.add_argument("--workload", nargs=3, type=int, action="append", metavar=("PATHS", "DATES", "TRADES"),
                   help="repeat to select matched workloads; defaults cover 1k/10k/100k paths, 12/60 dates, and 1/10/100 trades")
    p.add_argument("--worker-engine", choices=("ingot", "pythonore"))
    p.add_argument("--worker-result", type=Path)
    p.add_argument("--worker-output", type=Path)
    p.add_argument("--paths", type=int)
    p.add_argument("--dates", type=int)
    p.add_argument("--trades", type=int)
    p.add_argument("--probe-only", action="store_true")
    p.add_argument("--probe-engine", choices=("ingot", "pythonore"))
    args = p.parse_args()

    if args.worker_engine:
        if not all((args.worker_result, args.worker_output, args.paths, args.dates, args.trades)):
            p.error("worker mode requires output, result, paths, dates, and trades")
        return worker(args)
    if args.probe_only:
        if not args.probe_engine:
            p.error("probe mode requires --probe-engine")
        return probe(args)

    pyroot = args.pythonore_root.resolve()
    pyexe = Path(args.pythonore_python).expanduser().absolute()
    workloads = tuple(tuple(x) for x in (args.workload or DEFAULT_WORKLOADS))
    for paths, dates, trades in workloads:
        if paths <= 0 or dates < 2 or trades <= 0:
            p.error("workloads require positive paths/trades and at least two dates")

    ingot_env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    pythonore_env = dict(os.environ, PYTHONPATH=str(pyroot / "src"))
    report: dict[str, object] = {
        "schema_version": 2,
        "status": "EXECUTION_FAILURE",
        "correctness_gate": {"status": "NOT_RUN", "atol": ATOL, "rtol": RTOL},
        "provenance": {
            "ingot_commit": git_probe(REPO, "rev-parse", "HEAD"),
            "ingot_dirty_status": git_probe(REPO, "status", "--porcelain", "--untracked-files=all").splitlines(),
            "ingot_source_sha256": selected_source_hash(),
            "pythonore_root": str(pyroot),
            "pythonore_pin": CURRENT_PIN,
            "pythonore_head": git_probe(pyroot, "rev-parse", "HEAD"),
            "pythonore_source_sha256_and_file_count": source_hash(pyroot / "src"),
            "pythonore_dirty_status": git_probe(pyroot, "status", "--porcelain", "--untracked-files=all").splitlines(),
            "synthetic_input_sha256": hashlib.sha256(json.dumps({
                "alpha_times": ALPHA_TIMES, "alpha_values": ALPHA_VALUES,
                "kappa_times": KAPPA_TIMES, "kappa_values": KAPPA_VALUES,
                "scaling": SCALING, "flat_rate": FLAT_RATE, "seed": SEED,
                "workloads": workloads,
            }, sort_keys=True).encode()).hexdigest(),
            "commands": sys.argv,
        },
        "environment": {"platform": platform.platform(), "ingot_python": sys.version,
                        "pythonore_interpreter": str(pyexe), "cpu_count": os.cpu_count(),
                        "thread_settings": {k: v for k, v in os.environ.items() if "THREAD" in k.upper()}},
        "model": {"model": "piecewise 1F LGM", "alpha_times_years": ALPHA_TIMES,
                  "alpha_values": ALPHA_VALUES, "kappa_times_years": KAPPA_TIMES,
                  "kappa_values": KAPPA_VALUES, "scaling": SCALING,
                  "flat_continuous_rate": FLAT_RATE, "rng": "NumPy PCG64", "seed": SEED,
                  "trade_maturity_years": "observation_time + 1.0 + 0.01 * trade_index"},
        "method": {"warmup_runs_per_workload_engine": 1, "timed_runs_per_workload_engine": 5,
                   "phases": ["cold subprocess import", "warmed compute"],
                   "correctness_before_speed": True,
                   "memory": "tracemalloc peak during compute and worker process ru_maxrss high-water mark"},
        "results": [],
    }
    if report["provenance"]["pythonore_head"] != CURRENT_PIN or not pyexe.is_file():
        report["status"] = "ENVIRONMENT_BLOCKED"
        report["correctness_gate"] = {"status": "NOT_RUN", "reason": "pinned PythonORE checkout or interpreter unavailable"}
    else:
        results = []
        with tempfile.TemporaryDirectory(prefix="ingot-lgm-benchmark-") as tmp:
            base = Path(tmp)
            try:
                cold = {
                    "ingot": _cold_probe(Path(sys.executable), Path(__file__).resolve(), "ingot", ingot_env),
                    "pythonore": _cold_probe(pyexe, Path(__file__).resolve(), "pythonore", pythonore_env),
                }
                for index, (paths, dates, trades) in enumerate(workloads):
                    rec: dict[str, object] = {"workload": {"paths": paths, "dates_including_t0": dates, "trades": trades}}
                    output_paths = {"ingot": base / f"{index}-ingot",
                                    "pythonore": base / f"{index}-pythonore"}
                    worker_details = {}
                    try:
                        for engine, python, env in (("ingot", Path(sys.executable), ingot_env),
                                                    ("pythonore", pyexe, pythonore_env)):
                            result_path = base / f"{index}-{engine}.json"
                            command = [str(python), str(Path(__file__).resolve()),
                                       "--worker-engine", engine,
                                       "--worker-result", str(result_path),
                                       "--worker-output", str(output_paths[engine]),
                                       "--paths", str(paths), "--dates", str(dates), "--trades", str(trades)]
                            start = time.perf_counter()
                            run(command, env)
                            worker_seconds = time.perf_counter() - start
                            worker_details[engine] = json.loads(result_path.read_text())
                            worker_details[engine]["worker_subprocess_seconds"] = worker_seconds
                            worker_details[engine]["worker_command"] = command
                        comparisons = _compare_outputs(output_paths["ingot"], output_paths["pythonore"])
                        rec["correctness"] = comparisons
                        rec["status"] = "PASS" if all(v["status"] == "PASS" for v in comparisons.values()) else "FAIL"
                        if rec["status"] == "PASS":
                            rec["performance"] = worker_details
                            ingot_median = statistics.median(worker_details["ingot"]["compute_seconds"])
                            pythonore_median = statistics.median(worker_details["pythonore"]["compute_seconds"])
                            rec["performance"]["pythonore_over_ingot_compute_ratio"] = pythonore_median / ingot_median
                    except Exception as exc:
                        rec["status"] = "EXECUTION_FAILURE"
                        rec["detail"] = f"{type(exc).__name__}: {exc}"
                    results.append(rec)
                correctness_status = "PASS" if len(results) == len(workloads) and all(r["status"] == "PASS" for r in results) else (
                    "FAIL" if any(r["status"] == "FAIL" for r in results) else "EXECUTION_FAILURE")
                report["correctness_gate"] = {"status": correctness_status, "workloads": len(results),
                                               "tolerances": {"atol": ATOL, "rtol": RTOL}}
                if correctness_status == "PASS":
                    from ingot.validation.fast import Status, TimingResult, record_dict

                    runtime = {}
                    for engine, python, env in (("ingot", Path(sys.executable), ingot_env),
                                                ("pythonore", pyexe, pythonore_env)):
                        probe_command = [str(python), "-c",
                                         "import importlib.metadata as m,sys,numpy as np,json; "
                                         "print(json.dumps({'python':sys.version,'numpy':np.__version__,'QuantLib':m.version('QuantLib')}))"]
                        runtime[engine] = json.loads(run(probe_command, env).stdout)
                    report["runtime_versions"] = runtime
                    report["cold_subprocess"] = {
                        engine: record_dict(TimingResult(
                            "cold_import_subprocess", Status.PASS, tuple(detail["samples_seconds"]),
                            float(detail["median_seconds"]), tuple(detail["range_seconds"]), None,
                            {"command": detail["command"], "warmup_processes": 1}, runtime[engine]))
                        for engine, detail in cold.items()
                    }
                    for rec in results:
                        raw_performance = rec["performance"]
                        performance = {}
                        for engine in ("ingot", "pythonore"):
                            raw = raw_performance[engine]
                            performance[engine] = {
                                "worker_command": raw["worker_command"],
                                "worker_subprocess_seconds": raw["worker_subprocess_seconds"],
                                "process_peak_rss_bytes": raw["process_peak_rss_bytes"],
                                "process_peak_rss_mechanism": raw["process_peak_rss_mechanism"],
                                "output_sha256": raw["output_sha256"],
                                "array_shapes": raw["array_shapes"],
                                "compute_timing": record_dict(TimingResult(
                                    "warmed_compute", Status.PASS, tuple(raw["compute_seconds"]),
                                    statistics.median(raw["compute_seconds"]),
                                    (min(raw["compute_seconds"]), max(raw["compute_seconds"])),
                                    raw["python_tracemalloc_peak_bytes"], rec["workload"],
                                    {**runtime[engine],
                                     "process_peak_rss_bytes": raw["process_peak_rss_bytes"],
                                     "memory_mechanism": raw["process_peak_rss_mechanism"]})),
                            }
                        ingot_median = performance["ingot"]["compute_timing"]["median_seconds"]
                        pythonore_median = performance["pythonore"]["compute_timing"]["median_seconds"]
                        rec["performance"] = performance
                        rec["pythonore_over_ingot_compute_ratio"] = pythonore_median / ingot_median
                    report["results"] = results
                    report["status"] = "PASS"
                else:
                    report["results"] = [
                        {k: v for k, v in r.items()
                         if k not in {"performance", "pythonore_over_ingot_compute_ratio"}}
                        for r in results
                    ]
                    report["status"] = correctness_status
            except Exception as exc:
                report["status"] = "EXECUTION_FAILURE"
                report["correctness_gate"] = {"status": "NOT_RUN", "reason": f"{type(exc).__name__}: {exc}"}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "correctness": report["correctness_gate"]["status"],
                      "workloads": len(workloads), "output": str(args.output)}))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
