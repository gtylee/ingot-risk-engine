#!/usr/bin/env python3
"""Compare matched INGOT and pinned PythonORE LGM scenario workloads.

No native ORE executable is invoked. Compute timings are withheld unless state,
numeraire, and pathwise bond-price checks pass for every selected workload.
"""
from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import date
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
REFERENCE_DATE = date(2025, 1, 1)
DAY_COUNTER = "ACT/365F"
CURVE_PROVENANCE = "synthetic:matched-lgm-benchmark-flat-eur-v1"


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


def _add_months(value_date: date, months: int) -> date:
    month_index = value_date.year * 12 + value_date.month - 1 + months
    year, month_zero = divmod(month_index, 12)
    month = month_zero + 1
    day = min(value_date.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def _calendar_model_grid(date_count: int) -> tuple[tuple[date, ...], tuple[float, ...]]:
    month_offsets = tuple(index * 120 // (date_count - 1) for index in range(date_count))
    if len(set(month_offsets)) != date_count:
        raise ValueError("date count is too high for the 120-month benchmark horizon")
    dates = tuple(_add_months(REFERENCE_DATE, offset) for offset in month_offsets)
    # The model clock is derived directly from the selected calendar dates.
    times = tuple((value_date - REFERENCE_DATE).days / 365.0 for value_date in dates)
    return dates, times


def _workload_spec(paths: int, dates: int, bond_queries: int) -> dict[str, object]:
    calendar_dates, model_times = _calendar_model_grid(dates)
    horizon = model_times[-1] + 1.0 + 0.01 * (bond_queries - 1) + 0.1
    run_id = f"lgm-benchmark-{paths}-{dates}-{bond_queries}-{SEED}"
    return {
        "workload": {"paths": paths, "dates_including_t0": dates,
                     "conditional_bond_queries": bond_queries},
        "reference_date": REFERENCE_DATE.isoformat(),
        "model_clock": DAY_COUNTER,
        "calendar_dates": [value.isoformat() for value in calendar_dates],
        "model_times_years": list(model_times),
        "model_parameters": {"alpha_times_years": list(ALPHA_TIMES),
                             "alpha_values": list(ALPHA_VALUES),
                             "kappa_times_years": list(KAPPA_TIMES),
                             "kappa_values": list(KAPPA_VALUES),
                             "scaling": SCALING, "shift": 0.0},
        "identity": {"run_id": run_id, "base_currency": "EUR", "measure_currency": "EUR",
                     "measure": "LGM", "path_count": paths, "path_id_first": 0,
                     "path_id_last": paths - 1, "seed": SEED, "rng": "NumPy PCG64"},
        "curve": {"reference_date": REFERENCE_DATE.isoformat(), "day_counter": DAY_COUNTER,
                  "interpolation": "log-linear-discount", "horizon_years": horizon,
                  "provenance": CURVE_PROVENANCE, "flat_continuous_rate": FLAT_RATE},
    }


def _continuous_curve_for_workload(spec: dict[str, object]):
    import numpy as np
    from ingot.curve_views import ContinuousCurveView

    return ContinuousCurveView(
        REFERENCE_DATE, DAY_COUNTER, "log-linear-discount", spec["curve"]["horizon_years"],
        CURVE_PROVENANCE,
        lambda value_date: (value_date - REFERENCE_DATE).days / 365.0,
        lambda t: float(np.exp(-FLAT_RATE * t)),
    )


def _worker_compute(engine: str, paths: int, dates: int, bond_queries: int):
    import numpy as np

    spec = _workload_spec(paths, dates, bond_queries)
    calendar_dates, times = _calendar_model_grid(dates)
    times = np.asarray(times, dtype=float)
    maturities = [[float(t + 1.0 + 0.01 * query) for query in range(bond_queries)]
                  for t in times[1:]]
    curve_rate = FLAT_RATE

    if engine == "ingot":
        from ingot.simulation import (LGM1F, LGMParams, MultiCcyLgmParams,
                                      SimulationConfig, SimulationGrid, simulate)

        ir_params = LGMParams(ALPHA_TIMES, ALPHA_VALUES, KAPPA_TIMES, KAPPA_VALUES,
                              scaling=SCALING)
        params = MultiCcyLgmParams({"EUR": ir_params}, {}, ((1.0,),))
        model = LGM1F(ir_params)
        curve = _continuous_curve_for_workload(spec)
        grid = SimulationGrid(calendar_dates, tuple(float(t) for t in times), DAY_COUNTER)
        config = SimulationConfig(paths, SEED, "EUR", "EUR", "LGM", rng="PCG64",
                                  run_id=spec["identity"]["run_id"])

        def compute():
            scenario = simulate(params, {"EUR": curve}, {}, grid, config)
            state = scenario.rate_states["EUR"]
            numeraires = scenario.numeraires["EUR"]
            bond_prices = np.empty((dates - 1, bond_queries, paths), dtype=float)
            for row, t in enumerate(times[1:], start=1):
                xt = state[row]
                for query, maturity in enumerate(maturities[row - 1]):
                    bond_prices[row - 1, query] = model.conditional_bond(float(t), maturity, xt, curve)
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
            bond_prices = np.empty((dates - 1, bond_queries, paths), dtype=float)
            for row, t in enumerate(times[1:], start=1):
                xt = states[row]
                p0t = float(np.exp(-curve_rate * float(t)))
                for query, maturity in enumerate(maturities[row - 1]):
                    bond_prices[row - 1, query] = model.discount_bond(
                        float(t), maturity, xt, p0t, float(np.exp(-curve_rate * maturity))
                    )
            return states, numeraires, bond_prices

    else:
        raise ValueError(f"unknown worker engine: {engine}")

    return compute, spec


def worker(args: argparse.Namespace) -> int:
    import numpy as np
    import resource
    import tracemalloc

    compute, spec = _worker_compute(args.worker_engine, args.paths, args.dates,
                                    args.bond_queries)
    compute()  # one unreported warm-up in a fresh worker process
    result_arrays = None
    payload = {"engine": args.worker_engine, "spec": spec,
               "measurement": args.measure}
    if args.measure == "timing":
        samples = []
        for _ in range(5):
            result_arrays = None
            start = time.perf_counter()
            result_arrays = compute()
            samples.append(time.perf_counter() - start)
        assert result_arrays is not None
        state, numeraires, bond_prices = result_arrays
        args.worker_output.mkdir(parents=True, exist_ok=True)
        np.save(args.worker_output / "states.npy", state)
        np.save(args.worker_output / "numeraires.npy", numeraires)
        np.save(args.worker_output / "bond_prices.npy", bond_prices)
        payload.update({
            "compute_seconds": samples,
            "output": str(args.worker_output),
            "output_sha256": {name: file_hash(args.worker_output / f"{name}.npy")
                              for name in ("states", "numeraires", "bond_prices")},
            "array_shapes": {"states": list(state.shape), "numeraires": list(numeraires.shape),
                             "bond_prices": list(bond_prices.shape)},
        })
    elif args.measure == "memory":
        tracemalloc.start()
        start = time.perf_counter()
        result_arrays = compute()
        memory_compute_seconds = time.perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        rss_bytes = rss if sys.platform == "darwin" else rss * 1024
        state, numeraires, bond_prices = result_arrays
        payload.update({
            "memory_compute_seconds": memory_compute_seconds,
            "python_tracemalloc_peak_bytes": peak,
            "process_peak_rss_bytes": rss_bytes,
            "process_peak_rss_mechanism": "resource.getrusage(RUSAGE_SELF).ru_maxrss in a separate memory worker; includes interpreter, warm-up, and one profiled compute",
            "array_shapes": {"states": list(state.shape), "numeraires": list(numeraires.shape),
                             "bond_prices": list(bond_prices.shape)},
        })
    else:
        raise ValueError(f"unknown worker measurement: {args.measure}")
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
    p.add_argument("--workload", nargs=3, type=int, action="append", metavar=("PATHS", "DATES", "BOND_QUERIES"),
                   help="repeat to select matched workloads; the query count is conditional-bond evaluations, not portfolio trade count")
    p.add_argument("--worker-engine", choices=("ingot", "pythonore"))
    p.add_argument("--worker-result", type=Path)
    p.add_argument("--worker-output", type=Path)
    p.add_argument("--measure", choices=("timing", "memory"), default="timing")
    p.add_argument("--paths", type=int)
    p.add_argument("--dates", type=int)
    p.add_argument("--bond-queries", type=int)
    p.add_argument("--probe-only", action="store_true")
    p.add_argument("--probe-engine", choices=("ingot", "pythonore"))
    args = p.parse_args()

    if args.worker_engine:
        if not all((args.worker_result, args.paths, args.dates, args.bond_queries)):
            p.error("worker mode requires result, paths, dates, and bond queries")
        if args.measure == "timing" and args.worker_output is None:
            p.error("timing worker mode requires an output directory")
        return worker(args)
    if args.probe_only:
        if not args.probe_engine:
            p.error("probe mode requires --probe-engine")
        return probe(args)

    pyroot = args.pythonore_root.resolve()
    pyexe = Path(args.pythonore_python).expanduser().absolute()
    workloads = tuple(tuple(x) for x in (args.workload or DEFAULT_WORKLOADS))
    for paths, dates, bond_queries in workloads:
        if paths <= 0 or dates < 2 or bond_queries <= 0:
            p.error("workloads require positive paths/bond queries and at least two dates")
    workload_specs = tuple(_workload_spec(*workload) for workload in workloads)

    ingot_env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    pythonore_env = dict(os.environ, PYTHONPATH=str(pyroot / "src"))
    report: dict[str, object] = {
        "schema_version": 3,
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
                "workloads": workload_specs,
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
                  "conditional_bond_maturity_years": "observation_time + 1.0 + 0.01 * query_index"},
        "method": {"warmup_runs_per_workload_engine": 1, "timed_runs_per_workload_engine": 5,
                   "phases": ["cold import subprocess", "uninstrumented warmed compute", "separate memory probe"],
                   "correctness_before_speed": True,
                   "memory": "one separate profiled compute per fresh worker; tracemalloc and process ru_maxrss; no tracer during five timed compute runs"},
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
                for index, (paths, dates, bond_queries) in enumerate(workloads):
                    spec = workload_specs[index]
                    rec: dict[str, object] = {
                        "workload": spec["workload"],
                        "grid": {"reference_date": spec["reference_date"],
                                 "model_clock": spec["model_clock"],
                                 "calendar_dates": spec["calendar_dates"],
                                 "model_times_years": spec["model_times_years"]},
                        "scenario_identity": spec["identity"],
                        "curve": spec["curve"],
                    }
                    output_paths = {"ingot": base / f"{index}-ingot",
                                    "pythonore": base / f"{index}-pythonore"}
                    timing_details, memory_details = {}, {}
                    try:
                        for engine, python, env in (("ingot", Path(sys.executable), ingot_env),
                                                    ("pythonore", pyexe, pythonore_env)):
                            timing_result_path = base / f"{index}-{engine}-timing.json"
                            timing_command = [
                                str(python), str(Path(__file__).resolve()), "--worker-engine", engine,
                                "--measure", "timing", "--worker-result", str(timing_result_path),
                                "--worker-output", str(output_paths[engine]), "--paths", str(paths),
                                "--dates", str(dates), "--bond-queries", str(bond_queries),
                            ]
                            start = time.perf_counter()
                            run(timing_command, env)
                            timing_seconds = time.perf_counter() - start
                            timing_details[engine] = {
                                "record": json.loads(timing_result_path.read_text()),
                                "worker_seconds": timing_seconds,
                                "command": timing_command,
                            }

                            memory_result_path = base / f"{index}-{engine}-memory.json"
                            memory_command = [
                                str(python), str(Path(__file__).resolve()), "--worker-engine", engine,
                                "--measure", "memory", "--worker-result", str(memory_result_path),
                                "--paths", str(paths), "--dates", str(dates),
                                "--bond-queries", str(bond_queries),
                            ]
                            start = time.perf_counter()
                            run(memory_command, env)
                            memory_seconds = time.perf_counter() - start
                            memory_details[engine] = {
                                "record": json.loads(memory_result_path.read_text()),
                                "worker_seconds": memory_seconds,
                                "command": memory_command,
                            }

                        specs_match = all(
                            timing_details[engine]["record"]["spec"] == spec
                            and memory_details[engine]["record"]["spec"] == spec
                            for engine in ("ingot", "pythonore")
                        )
                        comparisons = _compare_outputs(output_paths["ingot"], output_paths["pythonore"])
                        comparisons["matched_scenario_identity_and_inputs"] = {
                            "status": "PASS" if specs_match else "FAIL",
                            "comparison": "full scenario identity, exact calendar/model-time grid, model, curve, and workload spec",
                        }
                        rec["correctness"] = comparisons
                        rec["status"] = "PASS" if all(v["status"] == "PASS" for v in comparisons.values()) else "FAIL"
                        if rec["status"] == "PASS":
                            rec["timing_details"] = timing_details
                            rec["memory_details"] = memory_details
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
                        raw_timing, raw_memory = rec.pop("timing_details"), rec.pop("memory_details")
                        performance = {}
                        for engine in ("ingot", "pythonore"):
                            timing = raw_timing[engine]
                            memory = raw_memory[engine]
                            raw = timing["record"]
                            mem = memory["record"]
                            compute_record = record_dict(TimingResult(
                                "warmed_compute", Status.PASS, tuple(raw["compute_seconds"]),
                                statistics.median(raw["compute_seconds"]),
                                (min(raw["compute_seconds"]), max(raw["compute_seconds"])),
                                None, rec["workload"],
                                {**runtime[engine], "timing_instrumentation": "none"}))
                            memory_record = record_dict(TimingResult(
                                "separate_memory_probe", Status.PASS,
                                (float(mem["memory_compute_seconds"]),),
                                float(mem["memory_compute_seconds"]),
                                (float(mem["memory_compute_seconds"]), float(mem["memory_compute_seconds"])),
                                int(mem["python_tracemalloc_peak_bytes"]), rec["workload"],
                                {**runtime[engine],
                                 "process_peak_rss_bytes": mem["process_peak_rss_bytes"],
                                 "memory_mechanism": mem["process_peak_rss_mechanism"],
                                 "measured_in_separate_worker": True}))
                            performance[engine] = {
                                "timing_worker_command": timing["command"],
                                "timing_worker_subprocess_seconds": timing["worker_seconds"],
                                "memory_worker_command": memory["command"],
                                "memory_worker_subprocess_seconds": memory["worker_seconds"],
                                "output_sha256": raw["output_sha256"],
                                "array_shapes": raw["array_shapes"],
                                "compute_timing": compute_record,
                                "memory_probe": memory_record,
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
                         if k not in {"performance", "timing_details", "memory_details",
                                      "pythonore_over_ingot_compute_ratio"}}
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
