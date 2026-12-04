#!/usr/bin/env python3
"""Run isolated INGOT and one pinned PythonORE reference lane; never invoke native ORE."""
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
PINS = {
    "historical": {"commit": "e2dff507ce68d30a8f23aa067f4a7112270bf635",
                   "root": Path("/private/tmp/pythonore-e2dff507c")},
    "current": {"commit": "79525e96ba022b4a15893132bcf72ef634cf1c9d",
                "root": Path("/private/tmp/pythonore-79525e96")},
}
ALL_CASES = ("minimal_eur_swap", "eur_ois_bootstrap", "multi_swap", "eur_cap_floor",
             "fx_gbp_usd", "gbp_usd_ois_bootstrap", "swap_2y_payer",
             "swap_5y_receiver_spread", "swap_10y_payer_spread", "swap_30y_receiver")
SUPPORTED_SWAP_CASES = ("minimal_eur_swap", "eur_ois_bootstrap", "swap_2y_payer",
                        "swap_5y_receiver_spread", "swap_10y_payer_spread", "swap_30y_receiver")
CASE_PATHS = {"swap_2y_payer": "validation/swap_2y_payer",
              "swap_5y_receiver_spread": "validation/swap_5y_receiver_spread",
              "swap_10y_payer_spread": "validation/swap_10y_payer_spread",
              "swap_30y_receiver": "validation/swap_30y_receiver"}
SUPPORTED = set(SUPPORTED_SWAP_CASES)
SEVERITY = {"PASS": 0, "UNSUPPORTED": 1, "DIAGNOSTIC_ONLY": 2,
            "ENVIRONMENT_BLOCKED": 3, "EXECUTION_FAILURE": 4, "FAIL": 5}

sys.path.insert(0, str(REPO / "src"))
from ingot.validation.fast import (  # noqa: E402
    REPORT_SCHEMAS, Status, compare_numeric, source_hash, source_manifest,
)
from ingot.validation.compare import ComparisonError, compare_csv  # noqa: E402


def aggregate_status(statuses: list[str]) -> str:
    """Order-independent, fail-closed aggregate; a supported regression stays FAIL."""
    return max(statuses or [Status.FAIL.value], key=lambda s: SEVERITY[s])


def compare_report(left: Path, right: Path, report_type: str) -> dict[str, Any]:
    schema = REPORT_SCHEMAS.get(report_type.casefold())
    if schema is None:
        raise NotImplementedError(f"no report contract declared for analytic {report_type!r}")
    import csv
    with left.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        header = tuple(reader.fieldnames or ())
        rows = list(reader)
    if header != schema.columns:
        raise ComparisonError(f"{schema.name} schema mismatch: expected={schema.columns!r}; got={header!r}")
    if not rows:
        raise ComparisonError(f"{schema.name} report is empty")
    with right.open(newline="", encoding="utf-8-sig") as f:
        other = csv.DictReader(f)
        if not tuple(other.fieldnames or ()):
            raise ComparisonError(f"{schema.name} comparison report has no header")
        if not list(other):
            raise ComparisonError(f"{schema.name} comparison report is empty")
    numeric = tuple(schema.numeric)
    tolerances = {name: (spec.atol, spec.rtol) for name, spec in schema.numeric.items()}
    result = compare_csv(left, right, key_columns=schema.keys, numeric_columns=numeric,
                         tolerances=tolerances)
    return {"schema": schema.to_dict(), "row_count": result.row_count,
            "max_absolute_error": result.max_absolute_error}


def find_file(root: Path, filename: str) -> Path:
    if not filename or Path(filename).is_absolute() or Path(filename).name != filename:
        raise ValueError(f"invalid generated report filename: {filename!r}")
    reject_symlinks(root, "generated report tree")
    matches = [p for p in root.rglob(filename) if p.is_file() and not p.is_symlink()
               and "ExpectedOutput" not in p.parts]
    if len(matches) != 1:
        raise FileNotFoundError(f"expected exactly one generated {filename} under {root}; got {matches}")
    result = matches[0].resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError(f"generated report escapes run root: {result}")
    return result


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def reject_symlinks(root: Path, description: str) -> None:
    if root.is_symlink() or any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError(f"symlinks are forbidden in {description}: {root}")


def stage(raw: Path, target: Path) -> dict[str, str]:
    src = raw / "Input"
    if not (src / "ore.xml").is_file():
        raise ValueError(f"missing raw Input/ore.xml: {raw}")
    if raw.is_symlink() or any(p.is_symlink() for p in raw.rglob("*")):
        raise ValueError(f"symlinks are forbidden in fixture tree: {raw}")
    shutil.copytree(src, target / "Input", symlinks=True,
                    ignore=shutil.ignore_patterns("Output", "ExpectedOutput", "Cache", "cache"))
    if any(p.is_symlink() for p in target.rglob("*")):
        raise ValueError("staged input tree contains a symlink")
    return {p.relative_to(target).as_posix(): digest(p)
            for p in sorted((target / "Input").rglob("*")) if p.is_file()}


def guard_input_tree(root: Path, entrypoint: str = "Input/ore.xml") -> list[dict[str, str]]:
    """Require every declared ORE input dependency to resolve inside the staged tree."""
    import xml.etree.ElementTree as ET
    base = root.resolve()
    if root.is_symlink() or any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("symlinks are forbidden in staged input tree")
    entry_relative = Path(entrypoint)
    entry = base / entry_relative
    if (entry_relative.is_absolute() or ".." in entry_relative.parts or
            not entry.is_file() or not entry.resolve().is_relative_to(base)):
        raise ValueError(f"unsafe or missing ORE entrypoint: {entrypoint}")
    tree = ET.parse(entry)
    setup_values = {
        p.get("name", ""): (p.text or "").strip()
        for p in tree.findall("./Setup/Parameter")
    }

    def configured_root(name: str, default: str | None = None) -> Path:
        value = setup_values.get(name, default or "")
        path = Path(value)
        if not value or path.is_absolute():
            raise ValueError(f"unsafe or missing Setup/{name} path: {value!r}")
        resolved = (base / path).resolve()
        if not resolved.is_relative_to(base):
            raise ValueError(f"unsafe Setup/{name} path: {value}")
        return resolved

    # Both runners execute with the staged case root as cwd. ORE and PythonORE
    # resolve Setup/inputPath and Setup/outputPath from that run directory.
    input_root = configured_root("inputPath", "Input")
    output_root = configured_root("outputPath", "Output")
    if not input_root.is_dir():
        raise FileNotFoundError(f"unresolved Setup/inputPath directory: {input_root}")
    if (output_root == input_root or output_root.is_relative_to(input_root) or
            input_root.is_relative_to(output_root)):
        raise ValueError("Setup/outputPath must be separate from Setup/inputPath")
    if not entry.resolve().is_relative_to(input_root):
        raise ValueError(f"ORE entrypoint is outside configured Setup/inputPath: {entrypoint}")

    resolved: list[dict[str, str]] = []
    resolved.extend([
        {"parameter": "inputPath", "path": input_root.relative_to(base).as_posix()},
        {"parameter": "outputPath", "path": output_root.relative_to(base).as_posix()},
    ])
    for param in tree.findall("./Setup/Parameter"):
        name, value = param.get("name", ""), (param.text or "").strip()
        if not name.lower().endswith("file") or name == "logFile" or not value:
            continue
        path = Path(value)
        target = ((entry.parent / path) if ".." in path.parts else (input_root / path)).resolve()
        if path.is_absolute() or not target.is_relative_to(base):
            raise ValueError(f"unsafe Setup/{name} path: {value}")
        if not target.is_file():
            raise FileNotFoundError(f"unresolved Setup/{name} dependency: {value} -> {target}")
        resolved.append({"parameter": name, "path": target.relative_to(base).as_posix()})
    input_names = {"simulationConfigFile", "pricingEnginesFile", "amcPricingEnginesFile",
                   "csaFile", "collateralBalancesFile", "scriptLibraryFile", "referenceDataFile"}
    for analytic in tree.findall("./Analytics/Analytic"):
        params = {p.get("name"): (p.text or "").strip() for p in analytic.findall("./Parameter")}
        if params.get("active", "").upper() != "Y":
            continue
        for name in input_names:
            value = params.get(name, "")
            if not value:
                continue
            path = Path(value)
            target = ((entry.parent / path) if ".." in path.parts else (input_root / path)).resolve()
            if path.is_absolute() or not target.is_relative_to(base):
                raise ValueError(f"unsafe active Analytics/{name} path: {value}")
            if not target.is_file():
                raise FileNotFoundError(f"unresolved active Analytics/{name} dependency: {value}")
            resolved.append({"parameter": f"{analytic.get('type')}.{name}",
                             "path": target.relative_to(base).as_posix()})
    return resolved


def run(command: list[str], cwd: Path, env: dict[str, str], timeout: int = 600) -> dict[str, Any]:
    try:
        p = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
        return {"command": command, "cwd": str(cwd), "exit_code": p.returncode,
                "stdout": p.stdout, "stderr": p.stderr}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"command": command, "cwd": str(cwd), "exit_code": None,
                "error": f"{type(exc).__name__}: {exc}"}


def git_probe(args: list[str], cwd: Path) -> str:
    result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else ""


def pythonore_lgm_kernel(pyroot: Path, pyexe: Path) -> dict[str, Any]:
    probe = (
        "import json; from pythonore.compute.lgm import LGM1F,LGMParams; "
        "m=LGM1F(LGMParams.constant(.2,.03,scaling=1.1)); "
        "print(json.dumps({'zeta':float(m.zeta(1.5))}))"
    )
    env = dict(os.environ, PYTHONPATH=str(pyroot / "src"))
    run_result = run([str(pyexe), "-c", probe], REPO, env)
    if run_result["exit_code"] == 0:
        try:
            run_result["zeta_result"] = json.loads(run_result["stdout"])
        except json.JSONDecodeError:
            run_result["exit_code"] = 1
    return run_result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lane", choices=tuple(PINS), default="current",
                        help="run one separately pinned historical or current PythonORE source lane")
    parser.add_argument("--case", choices=ALL_CASES, action="append")
    parser.add_argument("--fixture-root", type=Path, default=REPO / "tests/fixtures")
    parser.add_argument("--pythonore-root", type=Path)
    parser.add_argument("--pythonore-python", default="/private/tmp/pythonore-venv/bin/python")
    parser.add_argument("--output", type=Path, default=Path("pythonore-comparison.json"))
    args = parser.parse_args()
    lane = PINS[args.lane]
    pyroot = (args.pythonore_root or lane["root"]).resolve()
    pin = lane["commit"]
    # Preserve a venv's bin/python symlink: resolving it to the base interpreter
    # removes the venv site-packages and changes the effective runtime.
    pyexe = Path(args.pythonore_python).expanduser().absolute()
    selected = args.case or list(SUPPORTED_SWAP_CASES)
    ingot_source_files = source_manifest(REPO, ("src/ingot", "scripts/compare_pythonore.py",
                                                "src/ingot/reports/ore_csv.py",
                                                "src/ingot/validation/compare.py"))
    report: dict[str, Any] = {
        "schema_version": 2, "created_utc": datetime.now(timezone.utc).isoformat(),
        "lane": args.lane, "pythonore_pin": pin,
        "pythonore_head": git_probe(["rev-parse", "HEAD"], pyroot),
        "ingot_commit": git_probe(["rev-parse", "HEAD"], REPO),
        "ingot_source_sha256": source_hash(REPO, tuple(ingot_source_files)),
        "ingot_source_files": ingot_source_files,
        "ingot_dirty_status": git_probe(["status", "--porcelain", "--untracked-files=all"], REPO).splitlines(),
        "pythonore_source_files": source_manifest(pyroot, ("src",)),
        "pythonore_source_sha256": source_hash(pyroot, ("src",)),
        "pythonore_dirty_status": git_probe(["status", "--porcelain", "--untracked-files=all"], pyroot).splitlines(),
        "runtime": {"platform": platform.platform(), "python": sys.version,
                    "pythonore_python": str(pyexe), "cpu_count": os.cpu_count(),
                    "thread_settings": {k: v for k, v in os.environ.items() if "THREAD" in k.upper()}},
        "report_contracts": {k: v.to_dict() for k, v in REPORT_SCHEMAS.items()},
        "cases": [],
    }
    if report["pythonore_head"] != pin:
        report["status"] = Status.ENVIRONMENT_BLOCKED.value
        report["reason"] = f"{args.lane} PythonORE checkout is not pinned at {pin}"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(report["reason"])
        return 2
    if not pyexe.is_file():
        report["status"] = Status.ENVIRONMENT_BLOCKED.value
        report["reason"] = "configured PythonORE interpreter unavailable"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(report["reason"])
        return 2

    env_py_base = dict(os.environ, PYTHONPATH=str(pyroot / "src"))
    ingot_deps = run([sys.executable, "-c",
                      "import importlib.metadata as m,sys,json; print(json.dumps({'python':sys.version,'numpy':m.version('numpy'),'QuantLib':m.version('QuantLib')}))"],
                     REPO, dict(os.environ, PYTHONPATH=str(REPO / "src")))
    report["runtime"]["ingot_dependencies"] = ingot_deps
    pythonore_probe = run([str(pyexe), "-c",
                           "import importlib.metadata as m,sys,json; print(json.dumps({'python':sys.version,'numpy':m.version('numpy'),'QuantLib':m.version('QuantLib')}))"],
                          REPO, env_py_base)
    report["runtime"]["pythonore_dependencies"] = pythonore_probe
    report["lgm_zeta_gate"] = pythonore_lgm_kernel(pyroot, pyexe)
    zeta_target = 0.2 * 0.2 * 1.5 / (1.1 * 1.1)
    report["lgm_zeta_gate"]["independent_analytic"] = zeta_target
    try:
        from ingot.simulation import LGM1F, LGMParams
        ingot_zeta = float(LGM1F(LGMParams.constant(.2, .03, scaling=1.1)).zeta(1.5))
        report["lgm_zeta_gate"]["ingot"] = ingot_zeta
        remote = report["lgm_zeta_gate"].get("zeta_result", {}).get("zeta")
        report["lgm_zeta_gate"]["status"] = (Status.PASS.value if remote is not None
            and abs(ingot_zeta-zeta_target) <= 1e-14 and abs(remote-zeta_target) <= 1e-14
            else Status.FAIL.value if report["lgm_zeta_gate"].get("exit_code") == 0
            else Status.EXECUTION_FAILURE.value)
    except Exception as exc:
        report["lgm_zeta_gate"].update(status=Status.EXECUTION_FAILURE.value,
                                       detail=f"{type(exc).__name__}: {exc}")

    statuses = [report["lgm_zeta_gate"]["status"]]
    with tempfile.TemporaryDirectory(prefix=f"ingot-{args.lane}-compare-") as temp:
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
                rec["input_sha256"] = hashes_a
                rec["resolved_dependencies"] = guard_input_tree(ingot_dir)
                rec["resolved_pythonore_dependencies"] = guard_input_tree(py_dir)
                ingot_output_rel = next(d["path"] for d in rec["resolved_dependencies"]
                                        if d["parameter"] == "outputPath")
                ingot_output_root = ingot_dir / ingot_output_rel
                env_ingot = dict(os.environ, PYTHONPATH=str(REPO / "src"))
                env_py = dict(os.environ, PYTHONPATH=str(pyroot / "src"))
                ci = [sys.executable, "-m", "ingot", "Input/ore.xml"]
                artifact_dir = py_dir / "pythonore_artifacts"
                cp = [str(pyexe), "-m", "pythonore.apps.ore_snapshot_cli", "Input/ore.xml",
                      "--engine", "python", "--price", "--output-root", str(artifact_dir)]
                ri, rp = run(ci, ingot_dir, env_ingot), run(cp, py_dir, env_py)
                rec["commands"] = {"ingot": ri, "pythonore": rp}
                reject_symlinks(ingot_dir, "INGOT run tree")
                reject_symlinks(py_dir, "PythonORE run tree")
                rec["output_sha256"] = {
                    "ingot": {str(p.relative_to(ingot_dir)): digest(p) for p in ingot_output_root.rglob("*") if p.is_file() and p.suffix == ".csv"} if ingot_output_root.exists() else {},
                    "pythonore": {str(p.relative_to(artifact_dir)): digest(p) for p in artifact_dir.rglob("*") if p.is_file() and p.suffix == ".csv"} if artifact_dir.exists() else {}}
                if ri["exit_code"] != 0 or rp["exit_code"] != 0:
                    out = ri.get("stderr", "") + rp.get("stderr", "") + rp.get("stdout", "")
                    unsupported = "NotImplemented" in out
                    rec["status"] = (Status.FAIL.value if case in SUPPORTED and unsupported else
                                     Status.UNSUPPORTED.value if unsupported else
                                     Status.ENVIRONMENT_BLOCKED.value if "ModuleNotFoundError" in out else
                                     Status.EXECUTION_FAILURE.value)
                    rec["detail"] = out[-3000:]
                else:
                    import xml.etree.ElementTree as ET
                    tree = ET.parse(ingot_dir / "Input/ore.xml").getroot()
                    comparisons = []
                    for analytic in tree.findall("./Analytics/Analytic"):
                        params = {x.get("name"): (x.text or "").strip() for x in analytic.findall("./Parameter")}
                        if params.get("active", "").upper() != "Y":
                            continue
                        filename, kind = params.get("outputFileName", ""), analytic.get("type", "")
                        try:
                            contract = REPORT_SCHEMAS.get(kind.casefold())
                            if contract is None:
                                raise NotImplementedError(f"unsupported active analytic {kind!r}")
                            details = compare_report(find_file(ingot_output_root, filename),
                                                     find_file(artifact_dir, filename), kind)
                            comparisons.append({"file": filename, "analytic": kind,
                                                "status": Status.PASS.value, **details})
                        except NotImplementedError as exc:
                            comparisons.append({"file": filename, "analytic": kind,
                                                "status": Status.UNSUPPORTED.value, "detail": str(exc)})
                        except Exception as exc:
                            comparisons.append({"file": filename, "analytic": kind,
                                                "status": Status.FAIL.value,
                                                "detail": f"{type(exc).__name__}: {exc}"})
                    rec["comparisons"] = comparisons
                    rec["status"] = aggregate_status([c["status"] for c in comparisons])
                    if rec["status"] == Status.UNSUPPORTED.value and case in SUPPORTED:
                        rec["status"] = Status.FAIL.value
                statuses.append(rec["status"])
            except Exception as exc:
                rec["status"] = Status.EXECUTION_FAILURE.value
                rec["detail"] = f"{type(exc).__name__}: {exc}"
                statuses.append(rec["status"])
            report["cases"].append(rec)
    report["status"] = aggregate_status(statuses)
    report["flow_rows_total"] = sum(c.get("row_count", 0) for case in report["cases"]
                                    for c in case.get("comparisons", []) if c.get("analytic", "").casefold() in {"cashflow", "flows"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"lane": args.lane, "status": report["status"],
                      "cases": len(selected), "flow_rows_total": report["flow_rows_total"],
                      "output": str(args.output)}))
    return 0 if report["status"] == Status.PASS.value else 1


if __name__ == "__main__":
    raise SystemExit(main())
