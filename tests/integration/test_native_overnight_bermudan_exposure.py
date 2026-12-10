"""Fresh independent four-path native compounded-ON physical Bermudan gate."""
import csv
import gzip
from copy import deepcopy
import os
from pathlib import Path
import shutil
import subprocess
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from tests.fixtures.test_source_roots import ORE_GIT_ROOT
from ingot.adapters.scenario_inputs.exposure_observation_exercise_builder import build_observation_exercise_exposure
from ingot.reports.ore_cube import render_ore_cube_reports


@pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                    reason="fresh native comparison is opt-in")
def test_overnight_bermudan_full_native_cube(tmp_path):
    executable = Path(os.environ.get("INGOT_ORE_EXECUTABLE", str(
        ORE_GIT_ROOT / "build/apple-make-relwithdebinfo-arm64/App/ORE"))).resolve()
    if not executable.is_file() or not (ORE_GIT_ROOT / "Examples/Exposure/Input").is_dir():
        pytest.skip("native executable or original input unavailable")
    examples = tmp_path / "candidate/Examples"
    shutil.copytree(ORE_GIT_ROOT / "Examples/Input", examples / "Input")
    shutil.copytree(ORE_GIT_ROOT / "Examples/Exposure/Input", examples / "Exposure/Input")
    case = examples / "Exposure"
    tid = "BermudanSwaptionPhysical"
    portfolio = case / "Input/portfolio_swaption.xml"
    tree = ET.parse(portfolio)
    for trade in tree.getroot().findall("Trade"):
        if trade.get("id") != tid:
            tree.getroot().remove(trade)
    legs = tree.getroot().findall("./Trade/SwaptionData/LegData")
    for leg in legs:
        ET.SubElement(leg,"PaymentLag").text = "2D"
        ET.SubElement(leg,"PaymentCalendar").text = "TARGET"
        if leg.findtext("LegType") == "Floating":
            data = leg.find("FloatingLegData")
            data.find("Index").text = "EUR-EONIA"
            ET.SubElement(data.find("Spreads"),"Spread",startDate="2031-03-01").text = "0.0005"
            gearings = ET.SubElement(data,"Gearings")
            ET.SubElement(gearings,"Gearing").text = "1.0"
            ET.SubElement(gearings,"Gearing",startDate="2028-03-01").text = "0.8"
        else:
            ET.SubElement(leg.find("FixedLegData/Rates"),"Rate",startDate="2030-03-01").text = "0.025"
    tree.write(portfolio, encoding="utf-8", xml_declaration=True)
    simulation = case / "Input/simulation.xml"
    tree = ET.parse(simulation)
    tree.find("./Parameters/Samples").text = "4"
    tree.write(simulation,encoding="utf-8",xml_declaration=True)
    entrypoint = case / "Input/ore_swaption.xml"
    tree = ET.parse(entrypoint)
    for name in ("cashflow", "curves", "calibration"):
        tree.find(f"./Analytics/Analytic[@type='{name}']/Parameter[@name='active']").text = "N"
    npv = tree.find("./Analytics/Analytic[@type='npv']")
    for name in ("additionalResults", "additionalResultsReportPrecision"):
        parameter = npv.find(f"Parameter[@name='{name}']")
        if parameter is not None:
            npv.remove(parameter)
    tree.write(entrypoint,encoding="utf-8",xml_declaration=True)

    # ORE selects the explicitly configured nonstandard engine for stepped legs.
    pricing = examples / "Input/pricingengine.xml"
    tree = ET.parse(pricing)
    engine = deepcopy(tree.find("./Product[@type='BermudanSwaption']"))
    engine.set("type","BermudanSwaption_NonStandard")
    tree.getroot().append(engine)
    tree.write(pricing,encoding="utf-8",xml_declaration=True)

    # Raw inputs only on the candidate side; native execution occurs independently.
    native_examples = tmp_path / "native/Examples"
    shutil.copytree(examples,native_examples)
    native_case = native_examples / "Exposure"
    subprocess.run([str(executable),"Input/ore_swaption.xml"],cwd=native_case,
                   capture_output=True,text=True,check=True,timeout=120)
    assert not (case / "Output").exists()
    result = build_observation_exercise_exposure(entrypoint,path_count=4)
    assert set(result.marks) == {tid} and not result.excluded
    assert result.numeraires.path_ids == tuple(range(4))
    actual = result.deflated_marks[tid]
    # Canonical numerical layout is [date,path]; numeraire contract is [path,date].
    np.testing.assert_allclose(actual,result.marks[tid]/result.numeraires.values.array.T,rtol=0,atol=0)
    output = native_case / "Output/swaption"
    with (output / "rawcube.csv").open() as stream:
        raw = list(csv.DictReader(stream))
    rows = {(r["#Id"],int(r["DateIndex"]),int(r["Sample"]),int(r["Depth"])):r for r in raw}
    expected_keys = [(tid,0,0,0)] + [(tid,i,p+1,0) for i in range(1,len(result.dates)) for p in range(4)]
    assert len(raw) == len(rows) == 325 and list(rows) == expected_keys
    for key in expected_keys:
        assert rows[key]["Date"] == result.dates[key[1]].isoformat()
    native = np.array([[float(rows[(tid,i,p+1 if i else 0,0)]["Value"])
                        for p in range(4)] for i in range(len(result.dates))])
    # Native sample keys are 1-based in rawcube, 0-based in scenario receipt;
    # compare numeraires independently to reject sample relabelling/deflation bugs.
    scenario_path = output / "scenariodata.csv.gz"
    with scenario_path.open("rb") as stream:
        compressed = stream.read(2) == b"\x1f\x8b"
    opener = gzip.open if compressed else open
    with opener(scenario_path,"rt") as stream:
        scenario = [line for line in stream if not line.startswith("#")]
    numeraires = {(int(i),int(p)):float(v) for i,p,k,v in csv.reader(scenario) if int(k)==4}
    expected_numeraires = np.array([[numeraires[i,p] for p in range(4)] for i in range(1,len(result.dates))])
    np.testing.assert_allclose(result.numeraires.values.array.T[1:],expected_numeraires,rtol=0,atol=1e-10)
    assert result.exercises[tid].exercise_event_by_path == (-1,-1,3,-1)
    # Existing absolute raw-cube gate; exercise and delivered residual marks
    # included, not merely pre-exercise continuation or an aggregate RMSE.
    np.testing.assert_allclose(actual,native,rtol=0,atol=.15)
    np.testing.assert_array_equal(actual==0,native==0)
    candidate_csv, _ = render_ore_cube_reports(result.stored_discounted_cube,result.assignments)
    candidate_rows = {(r["#Id"],int(r["DateIndex"]),int(r["Sample"]),int(r["Depth"])):r
                      for r in csv.DictReader(candidate_csv.splitlines())}
    assert list(candidate_rows) == expected_keys
    for key, native_row in rows.items():
        assert candidate_rows[key]["Date"] == native_row["Date"]
        assert float(candidate_rows[key]["Value"]) == pytest.approx(float(native_row["Value"]),rel=0,abs=.15)
