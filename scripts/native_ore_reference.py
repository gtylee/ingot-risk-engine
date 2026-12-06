"""Run one source-bound native ORE reference lane and compare keyed raw reports."""
from __future__ import annotations

import csv
import gzip
import hashlib
import math
import os
import re
import subprocess
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any, Callable


MINIMAL_SETUP_ENTRYPOINT = "Examples/MinimalSetup/Input/ore.xml"
REPORT_KEYS: dict[str, tuple[str, ...]] = {
    "npv.csv": ("#TradeId",),
    "flows.csv": ("#TradeId", "LegNo", "CashflowNo"),
    "curves.csv": ("#Tenor", "Date"),
    "cube.csv.gz": ("#id", "date", "sample", "depth"),
    "scenariodata.csv.gz": ("#date", "sample", "key"),
    "rawcube.csv": ("#Id", "DateIndex", "Sample", "Depth"),
    "netcube.csv": ("#Id", "DateIndex", "Sample", "Depth"),
    "exposure_nettingset_CPTY_A.csv": ("#NettingSet", "Date"),
    "exposure_trade_Swap_20y.csv": ("#TradeId", "Date"),
    "xva.csv": ("#TradeId", "NettingSetId"),
}
ENGINE_SOURCE_PATHS = (
    "CMakeLists.txt", "App", "OREAnalytics", "OREData", "QuantExt", "QuantLib",
)


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _git_text(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def _native_provenance(executable: Path, source_root: Path,
                       expected_commit: str) -> dict[str, Any]:
    reasons: list[str] = []
    try:
        binary = executable.expanduser().resolve(strict=True)
        if not binary.is_file() or not os.access(binary, os.X_OK):
            reasons.append("native executable is not an executable file")
    except OSError as exc:
        binary = executable.expanduser().absolute()
        reasons.append(f"native executable is unavailable: {type(exc).__name__}: {exc}")

    try:
        root = source_root.expanduser().resolve(strict=True)
        actual_commit = _git_text(root, "rev-parse", "HEAD")
        dirty = subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=all",
             "--", *ENGINE_SOURCE_PATHS], text=True).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        root = source_root.expanduser().absolute()
        actual_commit = None
        dirty = None
        reasons.append(f"cannot verify native source checkout: {type(exc).__name__}: {exc}")

    if actual_commit != expected_commit:
        reasons.append("native source checkout commit differs from the requested pin")
    if dirty:
        reasons.append("native engine source tree has local changes")

    build_cache: Path | None = None
    for parent in (binary.parent, *binary.parents):
        candidate = parent / "CMakeCache.txt"
        if candidate.is_file():
            build_cache = candidate
            break
        if parent == root:
            break
    cache_source = None
    if build_cache is None:
        reasons.append("native executable has no nearby CMake build cache")
    else:
        for line in build_cache.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("CMAKE_HOME_DIRECTORY:"):
                cache_source = line.split("=", 1)[-1].strip()
                break
        if not cache_source or Path(cache_source).resolve() != root:
            reasons.append("native CMake cache source directory differs from the pinned checkout")
    try:
        binary.relative_to(root / "build")
    except ValueError:
        reasons.append("native executable is outside the pinned checkout build directory")

    version = None
    embedded_hash = None
    for option, label in (("--version", "version"), ("--hash", "hash")):
        try:
            result = subprocess.run([str(binary), option], capture_output=True,
                                    text=True, timeout=10, check=False)
            value = (result.stdout + result.stderr).strip()
            if result.returncode != 0:
                reasons.append(f"native executable {option} probe returned {result.returncode}")
        except (OSError, subprocess.TimeoutExpired) as exc:
            value = ""
            reasons.append(f"native executable {option} probe failed: {type(exc).__name__}")
        if label == "version":
            version = value or None
        elif value:
            match = re.search(r"\b([0-9a-fA-F]{7,40})\b", value)
            embedded_hash = match.group(1).lower() if match else value
            if (match and not expected_commit.startswith(embedded_hash)
                    and embedded_hash != expected_commit):
                reasons.append("native executable embedded source hash differs from the requested pin")

    try:
        binary_sha256 = _sha256(binary.read_bytes())
    except OSError:
        binary_sha256 = None

    return {
        "status": "PINNED_SOURCE_VERIFIED" if not reasons else "SOURCE_BINDING_REJECTED",
        "source_root": str(root), "source_commit": actual_commit,
        "expected_source_commit": expected_commit, "engine_source_worktree_clean": dirty == "",
        "build_cache": str(build_cache) if build_cache else None,
        "build_cache_source_root": cache_source,
        "executable": str(binary), "executable_sha256": binary_sha256,
        "version_probe": version, "embedded_source_hash": embedded_hash,
        "validation_errors": reasons,
    }


def _open_report(path: Path):
    with path.open("rb") as stream:
        compressed = stream.read(2) == b"\x1f\x8b"
    return gzip.open(path, "rt", encoding="utf-8-sig", newline="") if compressed else path.open(
        "r", encoding="utf-8-sig", newline="")


def _read_report(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with _open_report(path) as stream:
        lines = (line for line in stream if line.strip() and not line.startswith("# "))
        reader = csv.DictReader(lines, strict=True)
        if not reader.fieldnames:
            raise ValueError(f"{path.name} has no CSV header")
        rows = list(reader)
        if any(None in row for row in rows):
            raise ValueError(f"{path.name} contains a row wider than its header")
        return reader.fieldnames, rows


def _keyed_rows(rows: list[dict[str, str]], keys: tuple[str, ...],
                filename: str) -> dict[tuple[str, ...], dict[str, str]]:
    result: dict[tuple[str, ...], dict[str, str]] = {}
    for number, row in enumerate(rows, start=2):
        try:
            key = tuple(row[field] for field in keys)
        except KeyError as exc:
            raise ValueError(f"{filename} is missing key field {exc.args[0]!r}") from exc
        if key in result:
            raise ValueError(f"{filename} duplicates report key {key!r}")
        result[key] = row
    return result


def _compare_report_pair(native_root: Path, ingot_root: Path,
                         filename: str) -> dict[str, Any]:
    native_path, ingot_path = native_root / filename, ingot_root / filename
    if not native_path.is_file() or not ingot_path.is_file():
        return {"status": "MISSING_REPORT", "native_present": native_path.is_file(),
                "ingot_present": ingot_path.is_file()}
    keys = REPORT_KEYS[filename]
    try:
        native_header, native_rows = _read_report(native_path)
        ingot_header, ingot_rows = _read_report(ingot_path)
        if native_header != ingot_header:
            return {"status": "HEADER_MISMATCH", "native_columns": native_header,
                    "ingot_columns": ingot_header, "native_rows": len(native_rows),
                    "ingot_rows": len(ingot_rows)}
        native_map = _keyed_rows(native_rows, keys, filename)
        ingot_map = _keyed_rows(ingot_rows, keys, filename)
    except (OSError, UnicodeError, csv.Error, ValueError) as exc:
        return {"status": "REPORT_PARSE_ERROR",
                "error": f"{type(exc).__name__}: {exc}"}

    common = native_map.keys() & ingot_map.keys()
    numeric = defaultdict(lambda: {"cells": 0, "max_abs": 0.0, "sum_abs": 0.0,
                                   "max_key": None, "native_at_max": None,
                                   "ingot_at_max": None})
    numeric_format_differences = 0
    text_differences = 0
    for key in common:
        for column in native_header:
            native_value = native_map[key].get(column, "")
            ingot_value = ingot_map[key].get(column, "")
            if native_value == ingot_value:
                continue
            try:
                native_number = float(native_value)
                ingot_number = float(ingot_value)
            except (TypeError, ValueError):
                text_differences += 1
                continue
            if not math.isfinite(native_number) or not math.isfinite(ingot_number):
                text_differences += 1
                continue
            difference = abs(native_number - ingot_number)
            if difference == 0.0:
                numeric_format_differences += 1
                continue
            item = numeric[column]
            item["cells"] += 1
            if difference > item["max_abs"]:
                item["max_abs"] = difference
                item["max_key"] = list(key)
                item["native_at_max"] = native_value
                item["ingot_at_max"] = ingot_value
            item["sum_abs"] += difference

    numeric_summary = {
        column: {"different_cells": item["cells"], "max_abs": item["max_abs"],
                 "mean_abs": item["sum_abs"] / item["cells"],
                 "max_difference_key": item["max_key"],
                 "native_value_at_max": item["native_at_max"],
                 "ingot_value_at_max": item["ingot_at_max"]}
        for column, item in numeric.items()
    }
    native_only, ingot_only = len(native_map.keys() - ingot_map.keys()), len(ingot_map.keys() - native_map.keys())
    numeric_cells = sum(item["different_cells"] for item in numeric_summary.values())
    exact = not native_only and not ingot_only and not numeric_cells and not numeric_format_differences and not text_differences
    return {
        "status": "COMPARED", "key_fields": list(keys),
        "native_rows": len(native_rows), "ingot_rows": len(ingot_rows),
        "matched_keys": len(common), "native_only_keys": native_only,
        "ingot_only_keys": ingot_only, "header_equal": True,
        "numeric_differences": numeric_summary,
        "numeric_format_only_cells": numeric_format_differences,
        "text_difference_cells": text_differences,
        "exact_keyed_match": exact,
    }


def _sample_count_from_cube(path: Path) -> int | None:
    try:
        with _open_report(path) as stream:
            for line in stream:
                match = re.match(r"#\s*samples\s*:\s*([0-9]+)", line.strip())
                if match:
                    return int(match.group(1))
    except (OSError, UnicodeError, gzip.BadGzipFile):
        return None
    return None


def _sample_count_from_input(case_root: Path) -> int | None:
    try:
        root = ET.parse(case_root / "Input" / "simulation.xml").getroot()
        raw = root.findtext("./Parameters/Samples")
        return int((raw or "").strip())
    except (OSError, ET.ParseError, TypeError, ValueError):
        return None


def _file_inventory(output_root: Path) -> list[dict[str, Any]]:
    items = []
    for path in sorted(output_root.iterdir()):
        if not path.is_file() or path.is_symlink():
            continue
        raw = path.read_bytes()
        items.append({"file": path.name, "bytes": len(raw), "sha256": _sha256(raw),
                      "storage": "gzip" if raw[:2] == b"\x1f\x8b" else "plain"})
    return items


def run_native_ore_reference(
    source: Any, case: dict[str, Any], lane_root: Path, executable: Path,
    source_root: Path, expected_commit: str, timeout: int,
    stage_case: Callable[..., dict[str, Any]], output_directory: Callable[..., Path],
    ingot_output_root: Path, ingot_input_hashes: dict[str, str],
    ingot_path_count: int | None,
) -> dict[str, Any]:
    """Run the pinned native MinimalSetup entrypoint and compare its keyed reports."""
    if case.get("entrypoint") != MINIMAL_SETUP_ENTRYPOINT:
        return {"status": "NOT_APPLICABLE", "reason": "native lane currently supports MinimalSetup only"}
    provenance = _native_provenance(executable, source_root, expected_commit)
    if provenance["status"] != "PINNED_SOURCE_VERIFIED":
        return {"status": "SOURCE_BINDING_REJECTED", "native_provenance": provenance,
                "native_executable_invoked": False}

    lane_root.mkdir(parents=True, exist_ok=False)
    staged = stage_case(source, case, lane_root, derived_pricing_only=False)
    examples_root = lane_root / "Examples"
    case_root = examples_root / PurePosixPath(case["case_root"]).relative_to("Examples")
    entry_rel = PurePosixPath(case["entrypoint"]).relative_to(case["case_root"])
    entrypoint = case_root / entry_rel
    setup = ET.parse(entrypoint).getroot().find("./Setup/Parameter[@name='nThreads']")
    configured_threads = (setup.text or "").strip() if setup is not None else "1 (ORE default)"
    if setup is not None and configured_threads != "1":
        return {"status": "UNSUPPORTED_THREAD_CONFIGURATION",
                "native_provenance": provenance, "native_executable_invoked": False,
                "configured_threads": configured_threads}

    output_root = output_directory(entrypoint, case_root, examples_root)
    env = dict(os.environ)
    env.pop("INGOT_NATIVE_ORACLE", None)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "TBB_NUM_THREADS"):
        env[name] = "1"
    command = [provenance["executable"], str(entry_rel)]
    started = time.perf_counter()
    try:
        proc = subprocess.run(command, cwd=case_root, env=env, capture_output=True,
                              text=True, timeout=timeout, check=False)
        execution = {"command": command, "elapsed_seconds": time.perf_counter() - started,
                    "exit_code": proc.returncode,
                    "stdout_tail": proc.stdout[-4000:], "stderr_tail": proc.stderr[-4000:]}
    except subprocess.TimeoutExpired as exc:
        execution = {"command": command, "elapsed_seconds": time.perf_counter() - started,
                    "exit_code": None, "timeout_seconds": timeout,
                    "stdout_tail": str(exc.stdout or "")[-4000:],
                    "stderr_tail": str(exc.stderr or "")[-4000:]}
    if execution["exit_code"] != 0:
        return {"status": "NATIVE_EXECUTION_FAILURE", "native_provenance": provenance,
                "native_executable_invoked": True, "staging": staged,
                "execution": execution}

    native_sample_count = _sample_count_from_cube(output_root / "cube.csv.gz")
    source_sample_count = _sample_count_from_input(case_root)
    comparisons = {name: _compare_report_pair(output_root, ingot_output_root, name)
                   for name in REPORT_KEYS}
    all_reports_compared = all(item.get("status") == "COMPARED" for item in comparisons.values())
    exact_reports = all_reports_compared and all(
        item.get("exact_keyed_match") for item in comparisons.values())
    numeric_cells = sum(
        cell["different_cells"]
        for item in comparisons.values() if item.get("status") == "COMPARED"
        for cell in item.get("numeric_differences", {}).values())
    text_cells = sum(item.get("text_difference_cells", 0)
                     for item in comparisons.values() if item.get("status") == "COMPARED")
    raw_input_equal = staged.get("staged_input_sha256") == ingot_input_hashes
    path_count_equal = (source_sample_count is not None
                        and native_sample_count == source_sample_count
                        and ingot_path_count == source_sample_count)
    return {
        "status": "KEYED_DIAGNOSTIC_COMPLETE" if all_reports_compared else "KEYED_DIAGNOSTIC_INCOMPLETE",
        "acceptance": "NOT_ACHIEVED" if not exact_reports or not path_count_equal or not raw_input_equal
                      else "REPORTS_MATCHED_BUT_FULL_INGOT_REQUEST_REMAINS_SEPARATELY_REQUIRED",
        "parity_status": "EXACT_REPORT_PARITY" if exact_reports else "NOT_ESTABLISHED",
        "native_provenance": provenance,
        "native_executable_invoked": True,
        "thread_policy": {"ore_setup_nThreads": configured_threads,
                           "blas_and_parallel_environment_threads": 1},
        "staging": staged,
        "raw_input_closure_matches_ingot": raw_input_equal,
        "path_count": {"source_simulation_samples": source_sample_count,
                       "native_cube_samples": native_sample_count,
                       "ingot_diagnostic_samples": ingot_path_count,
                       "all_equal": path_count_equal},
        "execution": execution,
        "native_output_files": _file_inventory(output_root),
        "report_comparison": {
            "schema": "ingot-native-ore-keyed-report-comparison-v1",
            "required_reports": list(REPORT_KEYS),
            "all_reports_compared": all_reports_compared,
            "exact_keyed_report_parity": exact_reports,
            "different_numeric_cells": numeric_cells,
            "different_text_cells": text_cells,
            "reports": comparisons,
            "interpretation": "Raw numerical differences and matching rounded aggregates are reported independently; this comparison does not grant native-parity acceptance.",
        },
    }
