from __future__ import annotations

from io import BytesIO
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile

import pytest


_ORE_COMMIT = "bf423b2bfe863914618ff8062a28c58038a0d0ab"
_ORE_SOURCE = Path(os.environ.get(
    "INGOT_PINNED_ENGINE_SOURCE", "/Users/gordonlee/Documents/Engine"))
_RAW_PATHS = (
    "Examples/ore_examples_helper.py",
    "Examples/Input",
    "Examples/Legacy/Example_51/run.py",
    "Examples/Legacy/Example_51/Input",
)


def _archive_pinned_raw_tree(destination: Path) -> None:
    probe = subprocess.run(
        ["git", "-C", str(_ORE_SOURCE), "cat-file", "-e", f"{_ORE_COMMIT}^{{commit}}"],
        text=True,
        capture_output=True,
        check=False,
    )
    if probe.returncode != 0:
        pytest.skip(f"pinned ORE source commit {_ORE_COMMIT} is unavailable")
    archive = subprocess.run(
        ["git", "-C", str(_ORE_SOURCE), "archive", _ORE_COMMIT, *_RAW_PATHS],
        capture_output=True,
        check=True,
    ).stdout
    destination.mkdir(parents=True)
    with tarfile.open(fileobj=BytesIO(archive), mode="r:") as source_archive:
        source_archive.extractall(destination, filter="data")


def test_unchanged_pinned_example_launcher_and_output_consumers(tmp_path):
    tree = tmp_path / "raw-ore-tree"
    _archive_pinned_raw_tree(tree)
    case = tree / "Examples/Legacy/Example_51"
    assert (case / "run.py").is_file()
    assert (tree / "Examples/ore_examples_helper.py").is_file()
    assert not (case / "ExpectedOutput").exists()
    assert not (case / "Output").exists()

    # The pinned helper's first Unix candidate is ../../App/build/ore.
    executable = tree / "Examples/App/build/ore"
    executable.parent.mkdir(parents=True)
    executable.write_text(
        "#!/bin/sh\n"
        f"exec {shlex.quote(sys.executable)} -m ingot \"$@\"\n",
        encoding="utf-8",
    )
    executable.chmod(0o755)

    environment = os.environ.copy()
    environment.pop("ORE_EXAMPLES_USE_PYTHON", None)
    source_root = str(Path(__file__).resolve().parents[2] / "src")
    old_pythonpath = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = source_root if not old_pythonpath else (
        f"{source_root}{os.pathsep}{old_pythonpath}")
    launcher = subprocess.run(
        [sys.executable, "run.py"],
        cwd=case,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    assert launcher.returncode == 0, launcher.stdout + launcher.stderr
    assert "INGOT priced" in launcher.stdout or "INGOT Priced" in launcher.stdout
    assert "Get times from the log file:" in launcher.stdout
    assert launcher.stderr == ""
    assert "ORE done." not in launcher.stdout
    assert "Requested analytics" not in launcher.stdout

    log = (case / "Output/log.txt").read_text(encoding="utf-8")
    assert "INGOT run log" in log
    assert "ValuationEngine completed" not in log
    assert "\t" not in launcher.stdout

    helper_source = str(tree / "Examples")
    environment["PYTHONPATH"] = f"{helper_source}{os.pathsep}{environment['PYTHONPATH']}"
    consumer = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json, math; from ore_examples_helper import OreExample; "
            "reader=OreExample(dry=True); "
            "npv=reader.get_output_data_from_column('npv.csv', 4); "
            "flows=reader.get_output_data_from_column('flows.csv', 6); "
            "print(json.dumps({'npv_rows': len(npv), 'flow_rows': len(flows), "
            "'finite': all(math.isfinite(v) for v in npv + flows)}))",
        ],
        cwd=case,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    assert consumer.returncode == 0, consumer.stdout + consumer.stderr
    assert consumer.stderr == ""
    parsed = json.loads(consumer.stdout.splitlines()[-1])
    assert parsed == {"npv_rows": 2, "flow_rows": 308, "finite": True}

    # The named relative location contains only the INGOT wrapper, not native ORE.
    assert executable.is_file()
    assert "python" in executable.read_text(encoding="utf-8")
