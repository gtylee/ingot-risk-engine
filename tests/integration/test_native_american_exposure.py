"""Independent selective native American FD simulation and XVA evidence."""

from tests.fixtures.test_source_roots import ORE_GIT_ROOT
import csv
import os
from pathlib import Path
import shutil
import subprocess
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from ingot.adapters.scenario_inputs.exposure_observation_exercise_builder import build_observation_exercise_exposure

SOURCE = ORE_GIT_ROOT
IDS = {"AmericanSwaptionCash", "AmericanSwaptionPhysical"}


@pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                    reason="fresh native comparison is opt-in")
def test_original_american_exposure_against_independent_native_fd(tmp_path):
    executable = Path(os.environ.get("INGOT_ORE_EXECUTABLE", str(
        SOURCE / "build/apple-make-relwithdebinfo-arm64/App/ORE"))).resolve()
    if not executable.is_file() or not (SOURCE / "Examples/Exposure/Input").is_dir():
        pytest.skip("native executable or original input unavailable")
    ingot_examples = tmp_path / "ingot/Examples"
    shutil.copytree(SOURCE / "Examples/Input", ingot_examples / "Input")
    shutil.copytree(SOURCE / "Examples/Exposure/Input", ingot_examples / "Exposure/Input")
    case = ingot_examples / "Exposure"
    portfolio = case / "Input/portfolio_swaption.xml"
    tree = ET.parse(portfolio)
    for row in tree.getroot().findall("./Trade"):
        if row.get("id") not in IDS:
            tree.getroot().remove(row)
    tree.write(portfolio, encoding="utf-8", xml_declaration=True)
    simulation = case / "Input/simulation.xml"
    tree = ET.parse(simulation)
    samples = tree.getroot().findall(".//Samples")
    assert len(samples) == 1
    samples[0].text = "16"
    tree.write(simulation, encoding="utf-8", xml_declaration=True)
    native_examples = tmp_path / "native/Examples"
    shutil.copytree(ingot_examples, native_examples)
    native_case = native_examples / "Exposure"
    subprocess.run([str(executable), "Input/ore_swaption.xml"], cwd=native_case,
                   capture_output=True, text=True, check=True, timeout=120)
    assert not (case / "Output").exists()
    assert not (case / "ExpectedOutput").exists()
    result = build_observation_exercise_exposure(case / "Input/ore_swaption.xml", path_count=16)
    assert set(result.marks) == IDS and not result.excluded
    assert result.complete_netting_sets == ("CPTY_A",)
    output = native_case / "Output/swaption"
    raw = list(csv.DictReader((output / "rawcube.csv").open()))
    for tid in IDS:
        rows = {(int(row["DateIndex"]), int(row["Sample"])): row
                for row in raw if row["#Id"] == tid}
        assert len(rows) == 81*16+1
        ref = np.array([[float(rows[i,j+1]["Value"]) for j in range(16)] for i in range(1,82)])
        actual = result.deflated_marks[tid][1:]
        assert result.deflated_marks[tid][0,0] == pytest.approx(float(rows[0,0]["Value"]), abs=.0625, rel=0.)
        # Economic numerical evidence, not full-path rounding equality.
        # The native CSV writes four decimals, so negligible positive
        # continuation (<1e-7) is printed as exactly zero.
        np.testing.assert_equal(ref != 0., np.round(actual,4) != 0.)
        assert np.sqrt(np.mean((actual-ref)**2)/np.mean(ref**2)) < 2e-4
        assert max(abs(v) for v in result.option_calibrations[tid].fit.price_residuals) < 1e-12
    cash, physical = (result.exercises[f"AmericanSwaption{s}"] for s in ("Cash","Physical"))
    assert cash.exercise_event_by_path == physical.exercise_event_by_path
    for p,event in enumerate(cash.exercise_event_by_path):
        if event >= 0:
            row = result.dates.index(cash.effective_dates[event])
            assert np.all(cash.marks[row:,p] == 0.0)
            np.testing.assert_allclose(cash.marks[:row,p],physical.marks[:row,p],atol=1e-7,rtol=0.)
    combined = next(row for row in csv.DictReader((output / "xva.csv").open()) if not row["#TradeId"])
    adjustment = result.adjustments["CPTY_A"]
    assert adjustment.cva == pytest.approx(float(combined["CVA"]), rel=5e-4)
    assert adjustment.dva == float(combined["DVA"]) == 0.
