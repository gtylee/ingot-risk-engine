"""Fresh pinned ORE comparison of legal agreement calendars and MPOR modes."""
from __future__ import annotations

import os
import shutil
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from .active_mixed_stress_cases import stage_active_mixed
from .cases import original_sources, _execute, _raw_hashes, _rows, _set
from .gross_offset_cases import NETS

pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                                reason="fresh pinned native ORE comparison is opt-in")


@pytest.mark.parametrize("variant,mode,period,call,post,ia", [
    ("linear16", "Symmetric", "0W", "1D", "1D", 0),
    ("linear16", "AsymmetricCVA", "2W", "1D", "1D", 0),
    ("linear16", "AsymmetricDVA", "2W", "1D", "1D", 0),
    ("linear16", "Symmetric", "1W", "2D", "3D", 1500),
    ("swaps16", "AsymmetricCVA", "1W", "2D", "3D", 1500),
])
def test_native_active_mpor_mode(original_sources, tmp_path, variant, mode, period, call, post, ia):
    case, _ = stage_active_mixed(original_sources, tmp_path/"ingot",
                                     variant=variant, samples=4)
    entry = case/"Input/ore.xml"
    tree = ET.parse(entry)
    _set(tree.getroot(), "Analytics/Analytic[@type='xva']/Parameter[@name='calculationType']", mode)
    tree.write(entry)
    netting = case/"Input/netting.xml"
    tree = ET.parse(netting)
    for i, (_, net, _, _) in enumerate(NETS[:4]):
        details = tree.find(f"NettingSet[NettingSetId='{net}']/CSADetails")
        _set(details, "MarginPeriodOfRisk", period)
        _set(details, "MarginingFrequency/CallFrequency", call)
        _set(details, "MarginingFrequency/PostFrequency", post)
        _set(details, "IndependentAmount/IndependentAmountHeld", ia if i % 2 == 0 else -ia)
    tree.write(netting)
    shutil.copytree(tmp_path/"ingot", tmp_path/"native")
    native = tmp_path/"native/Examples/Case"
    hashes = _raw_hashes(case)
    expected = _execute(native, native=True)
    assert expected.returncode == 0, expected.stdout+expected.stderr
    candidate = _execute(case)
    assert hashes == _raw_hashes(case) == _raw_hashes(native)
    assert candidate.returncode == 0, candidate.stdout+candidate.stderr
    actual_xva = _rows(case, "xva.csv", ("#TradeId", "NettingSetId"))
    reference = _rows(native, "xva.csv", ("#TradeId", "NettingSetId"))
    maximum = 0.
    for _, net, _, _ in NETS:
        key=("",net)
        assert actual_xva[key]["CVA"] == reference[key]["CVA"], (net, actual_xva[key], reference[key])
        assert actual_xva[key]["COLVA"] == reference[key]["COLVA"], (net, actual_xva[key], reference[key])
        assert actual_xva[key]["CollateralFloor"] == reference[key]["CollateralFloor"]
        actual = _rows(case, f"exposure_nettingset_{net}.csv", ("Date",))
        expected = _rows(native, f"exposure_nettingset_{net}.csv", ("Date",))
        assert actual.keys() == expected.keys()
        for day, got in actual.items():
            for field in ("EPE", "ENE", "PFE", "ExpectedCollateral"):
                error = abs(float(got[field]) - float(expected[day][field]))
                maximum = max(maximum, error)
                assert error <= .010001, (mode, net, day, field, error)
    print(f"{mode}/{period}/{call}/{post}: 410 profile dates, maximum {maximum:g}; native net CVA exact cents")

    # Check native net cube values from both the API receipt and ordinary CLI output.
    native_cube = _rows(native, "netcube.csv", ("#Id", "DateIndex", "Sample", "Depth"))
    actual_cube = _rows(case, "netcube.csv", ("#Id", "DateIndex", "Sample", "Depth"))
    assert actual_cube.keys() == native_cube.keys()
    count = 0
    path_error = 0.
    for (net, day, path, depth), row in native_cube.items():
        if int(day) == 0:
            continue
        assert depth == "0"
        want = float(row["Value"])
        cli_value = float(actual_cube[(net, day, path, depth)]["Value"])
        assert abs(cli_value - want) <= abs(float(np.spacing(np.float32(want)))) + .000101
        path_error = max(path_error, abs(cli_value - want))
        count += 1
    assert count == len(NETS)*81*4
    print(f"{count} native net-cube pathwise values max stored-float difference {path_error:g}")


@pytest.mark.parametrize("variant", ["linear16", "swaps16"])
def test_native_active_marginal_allocation(original_sources, tmp_path, variant):
    case, _ = stage_active_mixed(original_sources, tmp_path/"ingot",
                                 variant=variant, samples=4)
    entry = case/"Input/ore.xml"
    tree = ET.parse(entry)
    analytic = tree.find("./Analytics/Analytic[@type='xva']")
    node = analytic.find("./Parameter[@name='allocationMethod']")
    if node is None:
        node = ET.SubElement(analytic, "Parameter", name="allocationMethod")
    node.text = "Marginal"
    tree.write(entry)
    shutil.copytree(tmp_path/"ingot", tmp_path/"native")
    native = tmp_path/"native/Examples/Case"
    hashes = _raw_hashes(case)
    expected = _execute(native, native=True)
    assert expected.returncode == 0, expected.stdout+expected.stderr
    actual = _execute(case)
    assert actual.returncode == 0, actual.stdout+actual.stderr
    assert hashes == _raw_hashes(case) == _raw_hashes(native)
    actual_xva = _rows(case, "xva.csv", ("#TradeId", "NettingSetId"))
    native_xva = _rows(native, "xva.csv", ("#TradeId", "NettingSetId"))
    assert actual_xva.keys() == native_xva.keys()
    for key, want in native_xva.items():
        got = actual_xva[key]
        assert got["AllocationMethod"] == want["AllocationMethod"] == "Marginal"
        for field in ("CVA", "DVA", "FBA", "FCA", "FBAexOwnSP", "FCAexOwnSP",
                      "FBAexAllSP", "FCAexAllSP", "COLVA", "CollateralFloor",
                      "AllocatedCVA", "AllocatedDVA", "BaselEPE", "BaselEEPE"):
            if want[field] == "#N/A":
                assert got[field] == want[field], (key, field, got[field], want[field])
            else:
                assert abs(float(got[field])-float(want[field])) <= 0.0051, (
                    key, field, got[field], want[field])
    for trade in (trade for trade, _net in actual_xva if trade):
        actual_exposure = _rows(case, f"exposure_trade_{trade}.csv", ("Date",))
        native_exposure = _rows(native, f"exposure_trade_{trade}.csv", ("Date",))
        assert actual_exposure.keys() == native_exposure.keys()
        for day, want in native_exposure.items():
            for field in ("AllocatedEPE", "AllocatedENE"):
                assert abs(float(actual_exposure[day][field])-float(want[field])) <= 0.0051, (
                    trade, day, field, actual_exposure[day][field], want[field])
    print(f"{variant}: active Marginal AllocatedEPE/ENE and AllocatedCVA/DVA match native cents")
