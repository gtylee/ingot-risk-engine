"""Fresh native comparison for configured ordinary-XML CVA spread buckets."""
from __future__ import annotations

from io import BytesIO
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from xml.etree import ElementTree as ET

import pytest

from tests.fixtures.test_source_roots import ORE_GIT_ROOT


_SOURCE = Path(os.environ.get("INGOT_PINNED_ENGINE_SOURCE", str(ORE_GIT_ROOT)))
_COMMIT = "bf423b2bfe863914618ff8062a28c58038a0d0ab"
_EXECUTABLE = Path(os.environ.get(
    "INGOT_ORE_EXECUTABLE", str(_SOURCE / "build/apple-make-relwithdebinfo-arm64/App/ore"),
)).resolve()
_REPORT = "cva_sensitivity_nettingset_CPTY_A.csv"
_GRID = "1Y,3Y,5Y,10Y"


def _archive_raw(destination: Path) -> None:
    exists = subprocess.run(
        ["git", "-C", str(_SOURCE), "cat-file", "-e", f"{_COMMIT}^{{commit}}"],
        check=False, capture_output=True,
    )
    if exists.returncode:
        pytest.skip(f"pinned ORE source {_COMMIT} is unavailable")
    raw = subprocess.run(
        ["git", "-C", str(_SOURCE), "archive", _COMMIT,
         "Examples/Input", "Examples/Exposure/Input"], check=True, capture_output=True,
    ).stdout
    destination.mkdir()
    with tarfile.open(fileobj=BytesIO(raw), mode="r:") as archive:
        archive.extractall(destination, filter="data")


def _enable_cva_buckets(case: Path) -> None:
    path = case / "Input/ore_fx.xml"
    tree = ET.parse(path)
    analytics = tree.getroot().find("./Analytics/Analytic[@type='xva']")
    assert analytics is not None
    params = {row.get("name"): row for row in analytics.findall("./Parameter")}
    for name, value in (("cvaSensi", "Y"), ("cvaSensiGrid", _GRID),
                        ("cvaSensiShiftSize", "0.0001")):
        if name not in params:
            params[name] = ET.SubElement(analytics, "Parameter", name=name)
        params[name].text = value
    tree.write(path, encoding="utf-8")


def _rows(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


@pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                    reason="fresh pinned native FX XVA comparison is opt-in")
def test_ordinary_fx_xml_active_cva_buckets_match_native_ore(tmp_path):
    if not _EXECUTABLE.is_file():
        pytest.skip("pinned native ORE executable unavailable")
    raw = tmp_path / "raw"
    _archive_raw(raw)
    native_root, ingot_root = tmp_path / "native", tmp_path / "ingot"
    shutil.copytree(raw, native_root)
    shutil.copytree(raw, ingot_root)
    native_case, ingot_case = native_root / "Examples/Exposure", ingot_root / "Examples/Exposure"
    _enable_cva_buckets(native_case)
    _enable_cva_buckets(ingot_case)
    assert not (native_case / "Output").exists()
    assert not (ingot_case / "Output").exists()

    subprocess.run([str(_EXECUTABLE), "Input/ore_fx.xml"], cwd=native_case,
                   check=True, capture_output=True, text=True, timeout=180)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    candidate = subprocess.run([sys.executable, "-m", "ingot", "Input/ore_fx.xml"],
                               cwd=ingot_case, env=env, capture_output=True,
                               text=True, timeout=180)
    # The classic FX XML also requests other analytics outside the bounded
    # lane; report publication is still successful with an explicit partial
    # run status, as it is through the normal CLI.
    assert candidate.returncode in {0, 255}, candidate.stdout + candidate.stderr
    if candidate.returncode == 255:
        assert "Original request remains incomplete" in candidate.stdout

    native_path, ingot_path = native_case / "Output/fx" / _REPORT, ingot_case / "Output/fx" / _REPORT
    native, actual = _rows(native_path), _rows(ingot_path)
    assert list(actual[0]) == [
        "#NettingSet", "Time", "CvaHazardRateSensitivity", "CvaSpreadSensitivity",
    ]
    assert list(native[0]) == list(actual[0])
    assert len(native) == len(actual) == 4
    assert [row["#NettingSet"] for row in actual] == ["CPTY_A"] * 4
    assert [row["Time"] for row in actual] == ["1.002740", "3.002740", "5.005479", "10.008219"]
    assert [row["Time"] for row in actual] == [row["Time"] for row in native]
    for got, expected in zip(actual, native, strict=True):
        assert got["#NettingSet"] == expected["#NettingSet"]
        assert abs(float(got["CvaHazardRateSensitivity"])
                   - float(expected["CvaHazardRateSensitivity"])) <= 2.1e-6
        assert abs(float(got["CvaSpreadSensitivity"])
                   - float(expected["CvaSpreadSensitivity"])) <= 2.1e-6
