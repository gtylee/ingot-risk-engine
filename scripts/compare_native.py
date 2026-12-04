#!/usr/bin/env python3
"""Compare native ORE, PythonORE, and INGOT using isolated raw-input runs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from ingot.validation.compare import ComparisonError, compare_csv  # noqa: E402

DEFAULT_TOLERANCE = (1e-8, 0.0)
REPORTS = {
    "npv": {
        "keys": ("#TradeId",),
        "tolerances": {
            "MaturityTime": (5e-7, 0.0),
            "NPV": (5e-7, 0.0),
            "NPV(Base)": (5e-7, 0.0),
            "Notional": (5e-3, 0.0),
            "Notional(Base)": (5e-3, 0.0),
        },
    },
    "cashflow": {
        "keys": ("#TradeId", "LegNo", "CashflowNo"),
        "tolerances": {
            "Amount": (5e-5, 0.0),
            "PresentValue": (1e-8, 0.0),
            "PresentValue(Base)": (1e-8, 0.0),
            "DiscountFactor": (5e-11, 0.0),
            "Accrual": (5e-11, 0.0),
            "AccruedAmount": (5e-5, 0.0),
            "Notional": (5e-5, 0.0),
            "Coupon": (5e-11, 0.0),
            "fixingValue": (5e-11, 0.0),
            "FXRate(Local-Base)": (5e-11, 0.0),
            "FloorStrike": (5e-11, 0.0),
            "CapStrike": (5e-11, 0.0),
            "FloorVolatility": (5e-11, 0.0),
            "CapVolatility": (5e-11, 0.0),
            "EffectiveFloorVolatility": (5e-11, 0.0),
            "EffectiveCapVolatility": (5e-11, 0.0),
        },
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def raw_fixture_copy(fixture: Path, destination: Path) -> dict[str, str]:
    """Copy and hash only Input; stale Output/ExpectedOutput never enter a run."""
    source = fixture / "Input"
    if not (source / "ore.xml").is_file():
        raise ValueError(f"fixture must contain Input/ore.xml: {fixture}")
    target = destination / "Input"
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("Output", "ExpectedOutput"))
    return {
        path.relative_to(destination).as_posix(): sha256(path)
        for path in sorted(target.rglob("*"))
        if path.is_file()
    }


def active_manifest(ore_xml: Path) -> list[dict[str, str]]:
    root = ET.parse(ore_xml).getroot()
    manifest = []
    for analytic in root.findall("./Analytics/Analytic"):
        params = {
            parameter.get("name"): (parameter.text or "").strip()
            for parameter in analytic.findall("./Parameter")
        }
        if params.get("active", "").upper() != "Y":
            continue
        output_name = params.get("outputFileName")
        analytic_type = analytic.get("type", "")
        if not output_name:
            raise ValueError(f"active analytic {analytic_type!r} has no outputFileName")
        manifest.append({"type": analytic_type, "file": output_name})
    if not manifest:
        raise ValueError("raw Input/ore.xml has no active Analytics; refusing vacuous acceptance")
    return manifest


def find_generated(root: Path, filename: str) -> Path:
    matches = [
        path for path in root.rglob(filename)
        if path.is_file() and "ExpectedOutput" not in path.parts
    ]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"expected exactly one generated {filename} under {root}; found {matches}"
        )
    return matches[0]


def run_command(command: list[str], cwd: Path, env: dict[str, str] | None = None) -> dict[str, Any]:
    try:
        result = subprocess.run(
            command, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, timeout=600,
        )
        return {"command": command, "cwd": str(cwd), "exit_code": result.returncode,
                "output": result.stdout}
    except Exception as exc:  # includes timeouts and unavailable executables
        return {"command": command, "cwd": str(cwd), "exit_code": None,
                "error": f"{type(exc).__name__}: {exc}"}


_EXCEPTION_LINE = re.compile(r"^[\w.]+(?:Error|Exception):\s*.+$")


def extract_exception(output: str) -> str:
    """Return the exception line from a traceback, even if run logs follow it."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    for line in reversed(lines):
        if _EXCEPTION_LINE.match(line):
            return line
    return lines[-1] if lines else "PythonORE exited without diagnostic output"


def source_provenance(repo: Path) -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True, capture_output=True,
    )
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=repo, text=True, capture_output=True,
    )
    files = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard", "src"],
        cwd=repo, text=True, capture_output=True,
    )
    source_hash = hashlib.sha256()
    source_entries = {}
    for relative in sorted(files.stdout.splitlines()):
        path = repo / relative
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
            source_entries[relative] = sha256(path)
            source_hash.update(relative.encode())
            source_hash.update(bytes.fromhex(source_entries[relative]))
    return {
        "commit": commit.stdout.strip() if commit.returncode == 0 else None,
        "dirty": bool(status.stdout.strip()),
        "status_porcelain": status.stdout.splitlines(),
        "source_tree_sha256": source_hash.hexdigest(),
        "source_file_sha256": source_entries,
    }


def runtime_versions(python: str, cwd: Path, env: dict[str, str]) -> dict[str, Any]:
    probe = (
        "import importlib.metadata as m, json, sys; "
        "get=lambda n: (m.version(n) if any(d.metadata['Name'].lower()==n.lower() for d in m.distributions()) else None); "
        "print(json.dumps({'python':sys.version,'QuantLib':get('QuantLib'),'numpy':get('numpy')}))"
    )
    return run_command([python, "-c", probe], cwd, env)


def effective_tolerances(
    report_type: str, filename: str, header: list[str], rows: list[dict[str, str]], fixture: str,
) -> tuple[tuple[str, ...], dict[str, tuple[float, float]], list[str]]:
    spec = REPORTS[report_type]
    keys = tuple(spec["keys"])
    numeric = []
    text = []
    tolerances = {}
    fixture_overrides: dict[str, tuple[float, float]] = {}
    if fixture == "eur_cap_floor" and filename in {"npv.csv", "flows.csv"}:
        fixture_overrides = {
            "NPV": (5e-7, 0.0),
            "NPV(Base)": (5e-7, 0.0),
            "PresentValue": (2e-7, 0.0),
            "PresentValue(Base)": (2e-7, 0.0),
        }
    for column in header:
        if column in keys:
            continue
        is_numeric = False
        for row in rows:
            value = (row.get(column) or "").strip()
            if not value or value.startswith("#"):
                continue
            try:
                float(value)
                is_numeric = True
                break
            except ValueError:
                continue
        if is_numeric:
            numeric.append(column)
            tolerances[column] = fixture_overrides.get(
                column, spec["tolerances"].get(column, DEFAULT_TOLERANCE)
            )
        else:
            text.append(column)
    return keys, tolerances, text


def compare_pair(
    left: Path, right: Path, report_type: str, filename: str, fixture: str,
) -> dict[str, Any]:
    with left.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        header = list(reader.fieldnames or [])
        rows = list(reader)
    if not header:
        raise ComparisonError(f"{left}: missing CSV header")
    keys, tolerances, text_columns = effective_tolerances(report_type, filename, header, rows, fixture)
    comparison = compare_csv(
        left, right, key_columns=keys, numeric_columns=tuple(tolerances),
        tolerances=tolerances,
    )
    return {
        **comparison.__dict__,
        "ordered_schema": header,
        "exact_text_columns": text_columns,
        "effective_tolerances": {
            column: {"atol": pair[0], "rtol": pair[1]}
            for column, pair in tolerances.items()
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=REPO / "tests/fixtures/minimal_eur_swap")
    parser.add_argument("--native-ore", type=Path,
                        default=Path.home() / "Documents/Engine/build/apple-make-relwithdebinfo-arm64/App/ore")
    parser.add_argument("--pythonore-python", default="/private/tmp/pythonore-venv/bin/python")
    parser.add_argument("--pythonore-root", type=Path, default=Path("/private/tmp/pythonore-e2dff507c"))
    parser.add_argument("--provenance-output", type=Path, default=Path("native-comparison.json"))
    args = parser.parse_args()
    fixture = args.fixture.resolve()
    native_exe = args.native_ore.resolve()
    pythonore_root = args.pythonore_root.resolve()
    try:
        pythonore_head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=pythonore_root,
            text=True, capture_output=True,
        )
    except OSError:
        pythonore_head = None
    provenance: dict[str, Any] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "fixture": fixture.name,
        "ingot_source": source_provenance(REPO),
        "pythonore_commit_pinned": "e2dff507ce68d30a8f23aa067f4a7112270bf635",
        "pythonore_source_commit": (
            pythonore_head.stdout.strip()
            if pythonore_head is not None and pythonore_head.returncode == 0 else None
        ),
        "pythonore_source_path": str(pythonore_root),
        "pythonore_source_references": [
            "scripts/validation/native_example_coverage.py",
            "tests/test_closeout_coupon_trace_diagnostic.py",
        ],
        "engines": {},
        "native_gate": {"status": "EXECUTION_FAILURE", "comparisons": []},
        "pythonore_comparisons": [],
    }
    pythonore_available = (
        (pythonore_root / "src/pythonore/apps/ore_snapshot_cli.py").is_file()
        and provenance["pythonore_source_commit"] == provenance["pythonore_commit_pinned"]
        and Path(args.pythonore_python).is_file()
    )
    if not pythonore_available:
        provenance["pythonore_status"] = "UNSUPPORTED"
        provenance["pythonore_reason"] = "pinned PythonORE source or configured interpreter unavailable"
    if not native_exe.is_file():
        provenance["native_gate"] = {
            "status": "EXECUTION_FAILURE",
            "reason": "native ORE executable unavailable",
            "comparisons": [],
        }
        provenance["pythonore_status"] = "UNSUPPORTED"
    else:
        with tempfile.TemporaryDirectory(prefix="ingot-three-engine-") as temporary:
            root = Path(temporary)
            run_dirs = {name: root / name for name in ("native", "pythonore", "ingot")}
            for path in run_dirs.values():
                path.mkdir()
            input_hashes = [raw_fixture_copy(fixture, path) for path in run_dirs.values()]
            if not (input_hashes[0] == input_hashes[1] == input_hashes[2]):
                raise RuntimeError("raw fixture copies do not match")
            provenance["input_sha256"] = input_hashes[0]
            manifest = active_manifest(run_dirs["ingot"] / "Input/ore.xml")
            provenance["analytics_manifest"] = manifest

            native_command = [str(native_exe), "Input/ore.xml"]
            pythonore_command = [
                args.pythonore_python, "-m", "pythonore.apps.ore_snapshot_cli",
                str(run_dirs["pythonore"] / "Input/ore.xml"), "--engine", "python", "--price",
                "--output-root", str(root / "pythonore-artifacts"),
            ]
            ingot_command = [
                sys.executable, "-m", "ingot", str(run_dirs["ingot"] / "Input/ore.xml"),
            ]
            env_pythonore = os.environ.copy()
            env_pythonore["PYTHONPATH"] = str(pythonore_root / "src")
            env_ingot = os.environ.copy()
            env_ingot["PYTHONPATH"] = str(REPO / "src")

            provenance["engines"]["native"] = run_command(native_command, run_dirs["native"])
            if pythonore_available:
                provenance["engines"]["pythonore"] = run_command(
                    pythonore_command, run_dirs["pythonore"], env_pythonore,
                )
            else:
                provenance["engines"]["pythonore"] = {
                    "command": pythonore_command,
                    "exit_code": None,
                    "status": "UNSUPPORTED",
                    "reason": provenance["pythonore_reason"],
                }
            provenance["engines"]["ingot"] = run_command(
                ingot_command, run_dirs["ingot"], env_ingot,
            )
            for engine, executable in (
                ("native", native_exe),
                ("pythonore", Path(args.pythonore_python)),
                ("ingot", Path(sys.executable)),
            ):
                provenance["engines"][engine]["binary"] = str(executable.resolve())
                provenance["engines"][engine]["binary_sha256"] = (
                    sha256(executable.resolve()) if executable.is_file() else None
                )
            provenance["engines"]["native"]["version_probe"] = run_command(
                [str(native_exe), "--version"], run_dirs["native"],
            )
            if pythonore_available:
                provenance["engines"]["pythonore"]["runtime_versions"] = runtime_versions(
                    args.pythonore_python, run_dirs["pythonore"], env_pythonore,
                )
            provenance["engines"]["ingot"]["runtime_versions"] = runtime_versions(
                sys.executable, run_dirs["ingot"], env_ingot,
            )
            provenance["engines"]["pythonore"]["source_version"] = provenance["pythonore_commit_pinned"]
            provenance["engines"]["ingot"]["source_version"] = provenance["ingot_source"]["commit"]

            native_gate = provenance["native_gate"]
            if not manifest:
                native_gate.update(status="UNSUPPORTED", reason="empty analytics manifest")
            elif (provenance["engines"]["native"].get("exit_code") != 0
                    or provenance["engines"]["ingot"].get("exit_code") != 0):
                native_gate.update(status="EXECUTION_FAILURE", reason="native ORE or INGOT process failed")
            else:
                native_gate["status"] = "ACCEPTED"
                native_outputs = run_dirs["native"]
                ingot_outputs = run_dirs["ingot"]
                for analytic in manifest:
                    report_type, filename = analytic["type"], analytic["file"]
                    if report_type not in REPORTS:
                        native_gate["comparisons"].append({
                            "file": filename, "status": "UNSUPPORTED",
                            "reason": f"no report contract declared for analytic {report_type!r}",
                        })
                        native_gate["status"] = "UNSUPPORTED"
                        continue
                    try:
                        result = compare_pair(
                            find_generated(native_outputs, filename),
                            find_generated(ingot_outputs, filename),
                            report_type, filename, fixture.name,
                        )
                        native_gate["comparisons"].append({
                            "file": filename, "analytic": report_type, "status": "ACCEPTED", **result,
                        })
                    except Exception as exc:
                        native_gate["comparisons"].append({
                            "file": filename, "analytic": report_type,
                            "status": "DIAGNOSTIC_ONLY", "error": f"{type(exc).__name__}: {exc}",
                        })
                        native_gate["status"] = "DIAGNOSTIC_ONLY"

            pythonore = provenance["engines"]["pythonore"]
            if pythonore.get("exit_code") == 0:
                provenance["pythonore_status"] = "ACCEPTED"
                py_outputs = root / "pythonore-artifacts"
                for analytic in manifest:
                    report_type, filename = analytic["type"], analytic["file"]
                    if report_type not in REPORTS:
                        provenance["pythonore_status"] = "UNSUPPORTED"
                        provenance["pythonore_comparisons"].append({
                            "file": filename, "status": "UNSUPPORTED",
                            "reason": f"no report contract declared for analytic {report_type!r}",
                        })
                        continue
                    for engine_name, output_root in (("native", run_dirs["native"]), ("ingot", run_dirs["ingot"])):
                        try:
                            result = compare_pair(
                                find_generated(output_root, filename),
                                find_generated(py_outputs, filename),
                                report_type, filename, fixture.name,
                            )
                            provenance["pythonore_comparisons"].append({
                                "file": filename, "engines": [engine_name, "pythonore"],
                                "status": "ACCEPTED", **result,
                            })
                        except Exception as exc:
                            provenance["pythonore_comparisons"].append({
                                "file": filename, "engines": [engine_name, "pythonore"],
                                "status": "DIAGNOSTIC_ONLY", "error": f"{type(exc).__name__}: {exc}",
                            })
                            provenance["pythonore_status"] = "DIAGNOSTIC_ONLY"
            else:
                output = pythonore.get("output", "")
                unsupported = pythonore.get("status") == "UNSUPPORTED" or "NotImplemented" in output
                provenance["pythonore_status"] = "UNSUPPORTED" if unsupported else "EXECUTION_FAILURE"
                pythonore["status"] = provenance["pythonore_status"]
                pythonore["reason"] = extract_exception(output) if output else pythonore.get("error")
                for analytic in manifest:
                    provenance["pythonore_comparisons"].append({
                        "file": analytic["file"], "status": provenance["pythonore_status"],
                        "reason": pythonore.get("reason"),
                    })

            for name, path in run_dirs.items():
                provenance.setdefault("generated_sha256", {})[name] = {
                    item.relative_to(path).as_posix(): sha256(item)
                    for item in path.rglob("*") if item.is_file() and "Output" in item.parts
                }
            artifact_root = root / "pythonore-artifacts"
            provenance["pythonore_artifact_sha256"] = {
                item.relative_to(artifact_root).as_posix(): sha256(item)
                for item in artifact_root.rglob("*") if item.is_file()
            } if artifact_root.exists() else {}

    provenance["status"] = provenance["native_gate"]["status"]
    output_path = args.provenance_output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(provenance, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({
        "native_gate": provenance["native_gate"]["status"],
        "pythonore": provenance.get("pythonore_status", "UNSUPPORTED"),
        "provenance": str(output_path),
    }, indent=2))
    return 0 if provenance["native_gate"]["status"] == "ACCEPTED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
