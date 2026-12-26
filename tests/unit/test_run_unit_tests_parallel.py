import json
from pathlib import Path
import shutil
import subprocess
import sys

from scripts.run_unit_tests_parallel import _partition_modules


def test_module_partitions_are_deterministic_complete_and_nonoverlapping():
    groups = {
        f"tests/unit/test_{index}.py": tuple(f"node-{n}" for n in range(size))
        for index, size in enumerate((9, 8, 7, 6, 5, 4, 3, 2, 1))
    }

    partitions = _partition_modules(groups, {}, 4)
    flattened = [module for partition in partitions for module in partition]

    assert partitions == _partition_modules(groups, {}, 4)
    assert len(flattened) == len(set(flattened))
    assert set(flattened) == set(groups)
    loads = [sum(len(groups[module]) for module in partition) for partition in partitions]
    assert max(loads) - min(loads) <= 1


def test_module_partition_uses_profile_weights_when_available():
    groups = {
        f"tests/unit/test_{index}.py": (f"node-{index}",)
        for index in range(4)
    }
    durations = {"tests/unit/test_0.py": 20.0, "tests/unit/test_1.py": 10.0}

    partitions = _partition_modules(groups, durations, 2)

    assert partitions == [
        ["tests/unit/test_0.py"],
        ["tests/unit/test_1.py", "tests/unit/test_2.py", "tests/unit/test_3.py"],
    ]


def test_cli_observes_slow_phase_and_persists_pytest_exits(tmp_path):
    root = tmp_path / "repo"
    scripts = root / "scripts"
    scripts.mkdir(parents=True)
    source = Path(__file__).resolve().parents[2] / "scripts"
    for name in ("run_unit_tests_parallel.py", "unit_shard_progress.py"):
        shutil.copyfile(source / name, scripts / name)
    tests = root / "tests"
    tests.mkdir()
    (tests / "test_pass.py").write_text(
        "from time import sleep\n"
        "def test_slow(capsys):\n"
        "    sleep(0.5)\n"
        "    print('normal captured test output')\n"
        "    assert capsys.readouterr().out == 'normal captured test output\\n'\n",
        encoding="utf-8",
    )
    (tests / "test_fail.py").write_text(
        "def test_failure():\n"
        "    assert False, 'intentional failure'\n",
        encoding="utf-8",
    )

    output = tmp_path / "receipts"
    result = subprocess.run(
        [sys.executable, str(scripts / "run_unit_tests_parallel.py"),
         "--workers", "2", "--heartbeat-seconds", "0.05", "--output-dir", str(output),
         "tests/test_pass.py", "tests/test_fail.py"],
        cwd=root, capture_output=True, text=True, timeout=30,
    )

    assert result.returncode == 1, result.stdout + result.stderr
    assert '"tests/test_pass.py::test_slow" call active for' in result.stdout
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["outcomes"] == {"failed": 1, "passed": 1}
    failed, passed = summary["modules"]
    for record, expected in ((failed, 1), (passed, 0)):
        assert record["returncode"] == record["pytest_returncode"] == expected
        log = Path(record["log"])
        status = log.with_name("status.json")
        assert json.loads(status.read_text(encoding="utf-8")) == record
        assert "active for" not in log.read_text(encoding="utf-8")
    assert "intentional failure" in failed["output_tail"]
    assert passed["status"] == "passed" and failed["status"] == "failed"
    phases = [
        json.loads(line)
        for line in Path(passed["phase_log"]).read_text(encoding="utf-8").splitlines()
    ]
    assert [(row["phase"], row["event"]) for row in phases] == [
        ("setup", "started"), ("setup", "finished"),
        ("call", "started"), ("call", "finished"),
        ("teardown", "started"), ("teardown", "finished"),
    ]
    assert phases[3]["duration_seconds"] >= 0.5
