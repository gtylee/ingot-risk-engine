"""Fresh native curves report, with independent original raw-only INGOT CLI."""
from __future__ import annotations

from tests.fixtures.test_source_roots import ORE_GIT_ROOT

import csv
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile

import pytest

from ingot.adapters.original_cli_reports import MANIFEST_FILENAME, select_original_cli_capability
from ingot.cli import main
from ingot.ore_definitions.curves import CurvesRequest


_SOURCE = Path(os.environ.get("INGOT_PINNED_ENGINE_SOURCE", str(ORE_GIT_ROOT)))
_COMMIT = "bf423b2bfe863914618ff8062a28c58038a0d0ab"
_INFLATION_NAMES = ("EUHICP", "EUHICPXT", "FRHICP", "UKRPI", "USCPI", "ZACPI")


@pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                    reason="selective native comparison is opt-in")
def test_original_curvebuilding_curves_cli_native_report(tmp_path):
    executable = Path(os.environ.get("INGOT_ORE_EXECUTABLE", str(
        _SOURCE / "build/apple-make-relwithdebinfo-arm64/App/ORE"))).resolve()
    if not executable.is_file():
        pytest.skip("pinned native executable unavailable")
    if subprocess.run(["git", "-C", str(_SOURCE), "cat-file", "-e", f"{_COMMIT}^{{commit}}"],
                      capture_output=True, check=False).returncode:
        pytest.skip("pinned source unavailable")
    paths = (
        "Examples/CurveBuilding/Input/ore_consistency_ois.xml",
        "Examples/CurveBuilding/Input/portfolio_consistency_ois.xml",
        *(f"Examples/Input/{name}" for name in (
            "market_20160205.txt", "fixings_20160205.txt", "curveconfig.xml",
            "conventions.xml", "todaysmarket.xml", "pricingengine.xml",
        )),
    )
    archive = subprocess.run(["git", "-C", str(_SOURCE), "archive", _COMMIT, *paths],
                             check=True, capture_output=True).stdout
    candidate_tree = tmp_path / "candidate"
    candidate_tree.mkdir()
    with tarfile.open(fileobj=BytesIO(archive), mode="r:") as tar:
        tar.extractall(candidate_tree, filter="data")
    native_tree = tmp_path / "native"
    shutil.copytree(candidate_tree, native_tree)
    native = native_tree / "Examples/CurveBuilding"
    candidate = candidate_tree / "Examples/CurveBuilding"
    name = "Input/ore_consistency_ois.xml"
    subprocess.run([str(executable), name], cwd=native, timeout=120,
                   capture_output=True, text=True, check=True)
    output = "Output/consistency/ois"
    assert not (candidate / output).exists()
    assert select_original_cli_capability(candidate / name) == "curvebuilding_scoped_reports"
    # Full original portfolio and calibration companion are still scoped.
    assert main([str(candidate / name)]) == 255
    manifest = json.loads((candidate / output / MANIFEST_FILENAME).read_text())
    assert manifest["complete"] is False
    artifacts = {row["name"]: row for row in manifest["artifacts"]}
    assert artifacts["curves.csv"]["status"] == "COMPLETE"
    assert artifacts["curves.csv"]["row_count"] == 240
    assert artifacts["npv.csv"]["status"] == "PARTIAL"
    assert artifacts["flows.csv"]["status"] == "PARTIAL"
    assert artifacts["todaysmarketcalibration.csv"]["status"] == "UNSUPPORTED"
    assert artifacts["todaysmarketcalibration_cashflows.csv"]["status"] == "UNSUPPORTED"

    def rows(path):
        with path.open(newline="") as stream:
            return list(csv.DictReader(stream))

    expected = rows(native / output / "curves.csv")
    actual = rows(candidate / output / "curves.csv")
    assert len(actual) == len(expected) == 240
    assert tuple(actual[0]) == tuple(expected[0])
    columns = tuple(expected[0])[2:]
    assert len(columns) == 37
    assert set(_INFLATION_NAMES) <= set(columns)
    assert CurvesRequest.from_ore_xml((candidate / name).read_bytes()).configuration == "default"
    for a, e in zip(actual, expected):
        assert (a["#Tenor"], a["Date"]) == (e["#Tenor"], e["Date"])
        for column in columns:
            # Existing BANK survival discrepancy is explicitly not strict parity.
            tolerance = 9.2e-5 if column == "BANK" else 1e-12
            assert float(a[column]) == pytest.approx(float(e[column]), rel=0, abs=tolerance)
