from __future__ import annotations

from tests.fixtures.test_source_roots import NATIVE_ROOT

import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest


_RAW_PATHS = (
    "Examples/ore_examples_helper.py",
    "Examples/Input",
    "Examples/Legacy/Example_51/run.py",
    "Examples/Legacy/Example_51/Input",
)


def _archive_pinned_raw_tree(destination: Path) -> None:
    # These exact launcher/input blobs match the historic ORE pin and are
    # staged from the public ancestor by scripts/stage_test_sources.py.
    if not NATIVE_ROOT.is_dir():
        pytest.skip("staged raw ORE source unavailable; run scripts/stage_test_sources.py")
    for relative in _RAW_PATHS:
        source = NATIVE_ROOT / relative
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target)
        else:
            shutil.copyfile(source, target)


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
    # The unchanged upstream helper imports matplotlib even for this no-plot
    # example. Initialise its font cache once, in a private test directory:
    # first-run cache messages must not be confused with INGOT stderr.
    environment["MPLCONFIGDIR"] = str(tmp_path / "matplotlib")
    subprocess.run(
        [sys.executable, "-c", "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot"],
        env=environment, text=True, capture_output=True, check=True,
    )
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
