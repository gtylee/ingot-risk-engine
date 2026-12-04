#!/usr/bin/env python3
"""Compare fresh INGOT and pinned PythonORE subprocess runs, never native ORE."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
PIN = "e2dff507ce68d30a8f23aa067f4a7112270bf635"
DEFAULT_PYORE = Path("/private/tmp/pythonore-e2dff507c")
sys.path.insert(0, str(REPO / "src"))
from ingot.validation.fast import Status, source_hash  # noqa: E402
from ingot.validation.compare import ComparisonError, compare_csv  # noqa: E402

# Ten established raw input cases; references are regenerated independently in subprocesses.
CASES = ("minimal_eur_swap", "eur_ois_bootstrap", "multi_swap", "eur_cap_floor",
         "fx_gbp_usd", "gbp_usd_ois_bootstrap", "swap_2y_payer",
         "swap_5y_receiver_spread", "swap_10y_payer_spread", "swap_30y_receiver")
CASE_PATHS = {"swap_2y_payer": "validation/swap_2y_payer",
              "swap_5y_receiver_spread": "validation/swap_5y_receiver_spread",
              "swap_10y_payer_spread": "validation/swap_10y_payer_spread",
              "swap_30y_receiver": "validation/swap_30y_receiver"}


def find_file(root: Path, name: str) -> Path:
    hits = [p for p in root.rglob(name) if p.is_file() and "ExpectedOutput" not in p.parts]
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one generated {name} under {root}, found {hits}")
    return hits[0]


def compare_report(left: Path, right: Path, report_type: str) -> dict[str, Any]:
    import csv
    with left.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f); header = list(reader.fieldnames or []); rows = list(reader)
    if not header:
        raise ComparisonError(f"{left}: missing CSV header")
    keys_by_type = {"npv": ("#TradeId",), "cashflow": ("#TradeId", "LegNo", "CashflowNo"),
                    "cashflows": ("#TradeId", "LegNo", "CashflowNo")}
    contract = keys_by_type.get(report_type.casefold())
    if contract is None:
        raise NotImplementedError(f"no declared report identity contract for {report_type}")
    keys = contract
    absent = set(keys) - set(header)
    if absent:
        raise ComparisonError(f"missing identity columns: {sorted(absent)}")
    numeric = []
    for col in header:
        if col in keys:
            continue
        vals = [(r.get(col) or "").strip() for r in rows]
        if any(v and not v.startswith("#") and _is_float(v) for v in vals):
            numeric.append(col)
    tolerances = {col: (1e-12, 1e-10) for col in numeric}
    result = compare_csv(left, right, key_columns=keys, numeric_columns=numeric,
                         atol=1e-12, rtol=1e-10, tolerances=tolerances)
    return {"row_count": result.row_count, "ordered_schema": header, "identity_columns": keys,
            "numeric_columns": numeric, "units": {c: c for c in numeric},
            "atol": 1e-12, "rtol": 1e-10, "max_absolute_error": result.max_absolute_error}


def _is_float(value: str) -> bool:
    try:
        float(value)
        return True
    except ValueError:
        return False


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stage(raw: Path, target: Path) -> dict[str, str]:
    src = raw / "Input"
    if not (src / "ore.xml").is_file():
        raise ValueError(f"missing raw Input/ore.xml: {raw}")
    shutil.copytree(src, target / "Input", ignore=shutil.ignore_patterns("Output", "ExpectedOutput", "Cache", "cache"))
    return {p.relative_to(target).as_posix(): digest(p) for p in sorted((target / "Input").rglob("*")) if p.is_file()}


def guard_input_tree(root: Path) -> None:
    """Reject traversal or absolute path references in XML path-like elements."""
    import xml.etree.ElementTree as ET
    for xml in (root / "Input").rglob("*.xml"):
        tree = ET.parse(xml)
        parent = {child: node for node in tree.iter() for child in node}
        for element in tree.iter():
            ancestor = element
            while ancestor is not None and ancestor.tag != "Analytic":
                ancestor = parent.get(ancestor)
            if ancestor is not None:
                active = {x.get("name"): (x.text or "").strip() for x in ancestor.findall("./Parameter")}
                if active.get("active", "").upper() != "Y":
                    continue
            for value in [element.text or "", *element.attrib.values()]:
                value = value.strip()
                if not value or "/" not in value and "\\" not in value:
                    continue
                candidate = Path(value)
                resolved = (xml.parent / candidate).resolve()
                if candidate.is_absolute() or not resolved.is_relative_to(root.resolve()):
                    raise ValueError(f"unsafe path reference in {xml}: {value}")


def run(command: list[str], cwd: Path, env: dict[str, str], timeout: int = 600) -> dict[str, Any]:
    try:
        p = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
        return {"command": command, "cwd": str(cwd), "exit_code": p.returncode,
                "stdout": p.stdout, "stderr": p.stderr}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"command": command, "cwd": str(cwd), "exit_code": None,
                "error": f"{type(exc).__name__}: {exc}"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", choices=CASES, action="append")
    ap.add_argument("--fixture-root", type=Path, default=REPO / "tests/fixtures")
    ap.add_argument("--pythonore-root", type=Path, default=DEFAULT_PYORE)
    ap.add_argument("--pythonore-python", default="/private/tmp/pythonore-venv/bin/python")
    ap.add_argument("--output", type=Path, default=Path("pythonore-comparison.json"))
    args = ap.parse_args()
    pyroot = args.pythonore_root.resolve()
    report: dict[str, Any] = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "ingot_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip(),
        "ingot_dirty_source_sha256": source_hash(REPO), "pythonore_pin": PIN,
        "environment": {"platform": platform.platform(), "python": sys.version,
                        "cpu_count": os.cpu_count(),
                        "thread_settings": {k: v for k, v in os.environ.items() if "THREAD" in k.upper()},
                        "dependencies": {}},
        "pythonore_checkout_head": None, "cases": []}
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=pyroot, capture_output=True, text=True)
    report["pythonore_checkout_head"] = head.stdout.strip() if head.returncode == 0 else None
    if report["pythonore_checkout_head"] != PIN:
        report["status"] = Status.ENVIRONMENT_BLOCKED.value
        report["reason"] = "PythonORE checkout must be detached at required pinned commit"
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(report["reason"])
        return 2
    pyexe = Path(args.pythonore_python)
    if not pyexe.is_file():
        report["status"] = Status.ENVIRONMENT_BLOCKED.value
        report["reason"] = "configured PythonORE interpreter is unavailable"
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(report["reason"])
        return 2
    selected = args.case or list(CASES)
    for package in ("numpy", "QuantLib"):
        probe = subprocess.run([sys.executable, "-c", f"import importlib.metadata as m; print(m.version('{package}'))"],
                               capture_output=True, text=True)
        report["environment"]["dependencies"][package] = probe.stdout.strip() if probe.returncode == 0 else None
    report["environment"]["pythonore_runtime"] = run(
        [str(pyexe), "-c", "import importlib.metadata as m,sys,json; "
         "print(json.dumps({'python':sys.version,'numpy':m.version('numpy'),"
         "'QuantLib':m.version('QuantLib')}))"], REPO, os.environ.copy())
    overall = Status.PASS
    with tempfile.TemporaryDirectory(prefix="ingot-fast-compare-") as temp:
        base = Path(temp)
        for case in selected:
            rec: dict[str, Any] = {"case_id": case, "status": Status.EXECUTION_FAILURE.value}
            try:
                fixture = args.fixture_root / CASE_PATHS.get(case, case)
                ingot_dir, py_dir = base / case / "ingot", base / case / "pythonore"
                ingot_dir.mkdir(parents=True); py_dir.mkdir(parents=True)
                hashes_a, hashes_b = stage(fixture, ingot_dir), stage(fixture, py_dir)
                if hashes_a != hashes_b:
                    raise RuntimeError("engine raw-input copies differ")
                guard_input_tree(ingot_dir); guard_input_tree(py_dir)
                rec["input_sha256"] = hashes_a
                env_ingot = dict(os.environ, PYTHONPATH=str(REPO / "src"))
                env_py = dict(os.environ, PYTHONPATH=str(pyroot / "src"))
                ci = [sys.executable, "-m", "ingot", "Input/ore.xml"]
                cp = [str(pyexe), "-m", "pythonore.apps.ore_snapshot_cli", "Input/ore.xml",
                      "--engine", "python", "--price", "--output-root", str(base / case / "py-artifacts")]
                ri, rp = run(ci, ingot_dir, env_ingot), run(cp, py_dir, env_py)
                rec["commands"] = {"ingot": ri, "pythonore": rp}
                artifact_dir = base / case / "py-artifacts"
                rec["engine_status"] = {
                    "ingot": Status.PASS.value if ri["exit_code"] == 0 else
                    Status.ENVIRONMENT_BLOCKED.value if "ModuleNotFoundError" in (ri.get("stderr", "")) else Status.EXECUTION_FAILURE.value,
                    "pythonore": Status.PASS.value if rp["exit_code"] == 0 else
                    Status.UNSUPPORTED.value if "NotImplemented" in (rp.get("stderr", "") + rp.get("stdout", "")) else Status.EXECUTION_FAILURE.value,
                }
                rec["output_sha256"] = {
                    "ingot": {str(p.relative_to(ingot_dir)): digest(p) for p in ingot_dir.rglob("*") if p.is_file() and p.suffix == ".csv"},
                    "pythonore": {str(p.relative_to(artifact_dir)): digest(p) for p in artifact_dir.rglob("*") if p.is_file() and p.suffix == ".csv"} if artifact_dir.exists() else {}}
                if ri["exit_code"] != 0 or rp["exit_code"] != 0:
                    text = (ri.get("stderr", "") + rp.get("stderr", "") + rp.get("stdout", ""))
                    engine_states = set(rec["engine_status"].values())
                    rec["status"] = (Status.ENVIRONMENT_BLOCKED.value if Status.ENVIRONMENT_BLOCKED.value in engine_states else
                                     Status.UNSUPPORTED.value if Status.UNSUPPORTED.value in engine_states else Status.EXECUTION_FAILURE.value)
                    rec["detail"] = text[-3000:]
                    overall = (Status.ENVIRONMENT_BLOCKED if rec["status"] == Status.ENVIRONMENT_BLOCKED.value else
                               Status.DIAGNOSTIC_ONLY if rec["status"] == Status.UNSUPPORTED.value else Status.EXECUTION_FAILURE)
                else:
                    import xml.etree.ElementTree as ET
                    root = ET.parse(ingot_dir / "Input/ore.xml").getroot()
                    analytics = []
                    for analytic in root.findall("./Analytics/Analytic"):
                        params = {x.get("name"): (x.text or "").strip() for x in analytic.findall("./Parameter")}
                        if params.get("active", "").upper() == "Y":
                            analytics.append((analytic.get("type", ""), params.get("outputFileName", "")))
                    comparisons = []
                    for kind, filename in analytics:
                        try:
                            left = find_file(ingot_dir, filename)
                            right = find_file(base / case / "py-artifacts", filename)
                            detail = compare_report(left, right, kind)
                            comparisons.append({"file": filename, "analytic": kind,
                                                "status": Status.PASS.value, **detail})
                        except NotImplementedError as exc:
                            comparisons.append({"file": filename, "analytic": kind,
                                                "status": Status.UNSUPPORTED.value, "detail": str(exc)})
                        except Exception as exc:
                            comparisons.append({"file": filename, "analytic": kind,
                                                "status": Status.FAIL.value,
                                                "detail": f"{type(exc).__name__}: {exc}"})
                    rec["comparisons"] = comparisons
                    rec["status"] = (Status.PASS.value if comparisons and all(c["status"] == Status.PASS.value for c in comparisons)
                                     else Status.DIAGNOSTIC_ONLY.value if comparisons and all(c["status"] == Status.UNSUPPORTED.value for c in comparisons)
                                     else Status.FAIL.value)
                    if rec["status"] != Status.PASS.value:
                        overall = Status.DIAGNOSTIC_ONLY if rec["status"] == Status.DIAGNOSTIC_ONLY.value else Status.FAIL
            except Exception as exc:
                rec["detail"] = f"{type(exc).__name__}: {exc}"
                overall = Status.EXECUTION_FAILURE
            report["cases"].append(rec)
    report["status"] = overall.value
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "cases": len(selected), "output": str(args.output)}))
    return 0 if overall == Status.PASS else 1


if __name__ == "__main__":
    raise SystemExit(main())
