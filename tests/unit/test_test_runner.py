from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "ingot_parallel_unit_runner", ROOT / "scripts/run_unit_tests_parallel.py"
)
assert SPEC is not None and SPEC.loader is not None
RUNNER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = RUNNER
SPEC.loader.exec_module(RUNNER)


def test_collection_groups_files_and_rejects_paths_outside_tests():
    groups = RUNNER._module_groups(
        "tests/unit/a.py::test_a1\ntests/unit/a.py::test_a2\ntests/unit/b.py::test_b\n"
    )
    assert groups == {
        "tests/unit/a.py": ("tests/unit/a.py::test_a1", "tests/unit/a.py::test_a2"),
        "tests/unit/b.py": ("tests/unit/b.py::test_b",),
    }
    with pytest.raises(ValueError, match="unsafe test path"):
        RUNNER._module_groups("tests/../../outside.py::test_escape\n")


def test_module_queue_prioritizes_measured_time_then_node_count():
    groups = {
        "tests/unit/a.py": ("a1",),
        "tests/unit/b.py": ("b1", "b2"),
        "tests/unit/c.py": ("c1", "c2", "c3"),
        "tests/unit/d.py": ("d1", "d2"),
    }
    order = RUNNER._module_order(groups, {
        "tests/unit/a.py": 9.0, "tests/unit/b.py": 8.0,
    })
    assert order == [
        "tests/unit/a.py", "tests/unit/b.py", "tests/unit/c.py", "tests/unit/d.py"
    ]


def test_duration_report_sums_setup_call_and_teardown_per_module():
    report = """============================= slowest durations =============================
0.20s setup tests/unit/a.py::test_a[one]
0.35s call     tests/unit/a.py::test_a[one]
0.05s teardown tests/unit/a.py::test_a[one]
0.11s call     tests/unit/b.py::test_b
0.00s call     tests/unit/c.py::test_c
"""

    assert RUNNER._module_durations(report) == {
        "tests/unit/a.py": pytest.approx(0.60),
        "tests/unit/b.py": pytest.approx(0.11),
        "tests/unit/c.py": pytest.approx(0.0025),
    }


def test_profile_requires_finite_positive_durations_and_repository_test_paths(tmp_path):
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({
        "schema_version": 1,
        "module_seconds": {"tests/unit/a.py": 0.25},
    }), encoding="utf-8")
    assert RUNNER._read_profile(profile) == {"tests/unit/a.py": 0.25}

    profile.write_text(json.dumps({
        "schema_version": 1,
        "module_seconds": {"tests/unit/a.py": float("nan")},
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid module duration"):
        RUNNER._read_profile(profile)

    profile.write_text(json.dumps({
        "schema_version": 1,
        "module_seconds": {"tests/../../outside.py": 1.0},
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid module duration"):
        RUNNER._read_profile(profile)


def test_runner_environment_isolated_and_single_threaded(tmp_path, monkeypatch):
    monkeypatch.setenv("INGOT_NATIVE_ORACLE", "1")
    monkeypatch.setenv("PYTHONPATH", "/existing/path")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "16")

    env = RUNNER._environment(ROOT, tmp_path)

    assert "INGOT_NATIVE_ORACLE" not in env
    assert env["PYTHONPATH"].split(os.pathsep) == [
        str(ROOT / "src"), str(ROOT / "tests/unit/provenance"), "/existing/path"
    ]
    assert env["OPENBLAS_NUM_THREADS"] == "1"
    assert env["OMP_NUM_THREADS"] == "1"
    assert env["BLIS_NUM_THREADS"] == "1"
    assert env["TMPDIR"] == env["TMP"] == env["TEMP"] == str(tmp_path)


def test_final_summary_pattern_avoids_duration_lines():
    assert RUNNER._SUMMARY_LINE.search("2 failed, 11 passed in 1.20s")
    assert not RUNNER._SUMMARY_LINE.search("2.00s call tests/unit/a.py::test_passed")


@pytest.mark.parametrize(("summary", "returncode", "expected", "outcomes", "warnings", "status"), [
    ("14 passed, 2 warnings in 1.20s", 0, 14, {"passed": 14}, 2, 0),
    ("1 passed, 1 warning in 1.20s", 0, 1, {"passed": 1}, 1, 0),
    ("1 failed, 1 passed, 3 warnings in 1.20s", 1, 2, {"failed": 1, "passed": 1}, 3, 1),
    ("1 passed, 2 warnings in 1.20s", 0, 2, {"passed": 1}, 2, 2),
    ("1 passed, 1 skipped, 2 xfailed, 4 warnings in 1.20s", 0, 4,
     {"passed": 1, "skipped": 1, "xfailed": 2}, 4, 0),
    ("3 warnings in 1.20s", 5, 1, {}, 3, 5),
    ("3 warnings during setup", 0, 1, {}, 0, 2),
])
def test_module_warning_summary_keeps_outcome_counts_and_exit_status(
        tmp_path, monkeypatch, summary, returncode, expected, outcomes, warnings, status):
    from types import SimpleNamespace

    def fake_run(_command, *, stdout, **_kwargs):
        stdout.write("UserWarning: warning is not a test outcome\n")
        stdout.write(summary + "\n")
        return SimpleNamespace(returncode=returncode)

    monkeypatch.setattr(RUNNER.subprocess, "run", fake_run)
    nodes = tuple(f"tests/unit/a.py::test_{i}" for i in range(expected))
    result = RUNNER._run_module(ROOT, tmp_path, 1, "tests/unit/a.py", nodes)
    assert result["outcomes"] == outcomes
    assert result["outcome_tests"] == sum(outcomes.values())
    assert result["warning_count"] == warnings
    assert result["returncode"] == status
    assert result["pytest_returncode"] == returncode
    assert summary in Path(result["log"]).read_text()
