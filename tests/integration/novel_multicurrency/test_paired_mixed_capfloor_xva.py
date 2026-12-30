"""Native paired term optionlet and IRS transport; no synthetic native outputs."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from ingot.ore_definitions.simulation_artifacts import read_ore_npv_cube
from .cases import original_sources, _set, _execute, _raw_hashes, _rows, _matching_cells, FLOW_KEYS, FLOW_TOL
from .test_mixed_capfloor_xva import _active_eur_option_book

pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
    reason="fresh paired mixed source parity requires the native oracle")


def stage_paired_options(source, destination, case_kind):
    case = _active_eur_option_book(source, destination)
    entry = case / "Input/ore.xml"
    config = ET.parse(entry)
    xva = config.find("./Analytics/Analytic[@type='xva']")
    _set(xva, "Parameter[@name='calculationType']", "NoLag")
    ET.SubElement(xva, "Parameter", name="mporCashFlowMode").text = (
        "BothPay" if case_kind == "actual" else "NonePay")
    if case_kind in {"long", "short"}:
        ET.SubElement(config.find("./Analytics/Analytic[@type='simulation']"),
                      "Parameter", name="storeFlows").text = "Y"
    config.write(entry)
    simulation = case / "Input/simulation.xml"
    tree = ET.parse(simulation)
    params = tree.find("./Parameters")
    _set(params, "Grid", "32,25W")
    ET.SubElement(params, "CloseOutLag").text = "2W"
    ET.SubElement(params, "MporMode").text = "StickyDate" if case_kind == "sticky" else "ActualDate"
    tree.write(simulation)
    if case_kind == "long":
        portfolio = case / "Input/book.xml"
        tree = ET.parse(portfolio)
        _set(tree.find("./Trade[@id='Options-Floor']"), "CapFloorData/LongShort", "Long")
        _set(tree.find("./Trade[@id='Options-Cap']"), "CapFloorData/Caps/Cap", ".001")
        tree.write(portfolio)
    return case


@pytest.mark.parametrize("case_kind", ("sticky", "actual", "long", "short"))
def test_paired_options_with_foreign_irs(original_sources, tmp_path, case_kind):
    native = stage_paired_options(original_sources, tmp_path / "native", case_kind)
    shutil.copytree(tmp_path / "native", tmp_path / "candidate")
    candidate = tmp_path / "candidate/Examples/Case"
    hashes = _raw_hashes(native)
    assert _raw_hashes(candidate) == hashes
    package = os.environ.get("INGOT_TEST_MIXED_WHEEL_SITE")
    ref = _execute(native, native=True)
    assert ref.returncode == 0, ref.stdout + ref.stderr
    actual = _execute(candidate, package_path=package)
    assert _raw_hashes(candidate) == _raw_hashes(native) == hashes
    expected = read_ore_npv_cube(native / "Output/cube.csv.gz")
    if case_kind == "short":
        # Pinned ORE applies the short multiplier to the instrument NPV
        # but not CashflowCalculator's non-OptionWrapper leg amounts.
        assert expected.t0_values[expected.ids.index("Options-Floor")] < 0
        flow = expected.values[expected.ids.index("Options-Floor"), :, :, 2:]
        assert flow[..., 0].max() > 3000 and not np.any(flow[..., 1])
        assert actual.returncode != 0
        assert "signed paired cap/floor requires long single-strike term optionlets" in actual.stdout + actual.stderr
        assert not (candidate / "Output/xva.csv").exists()
        # External signed native data must not bypass the short-option guard.
        output = candidate / "Output"
        output.mkdir(exist_ok=True)
        shutil.copyfile(native / "Output/cube.csv.gz", output / "cube.csv.gz")
        shutil.copyfile(native / "Output/scenariodata.csv.gz", output / "scenariodata.csv.gz")
        before = {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}
        _replay_request(candidate)
        run = _replay(candidate, package)
        assert run.returncode != 0 and "signed paired cap/floor requires" in run.stdout + run.stderr
        assert before == {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}
        return

    assert actual.returncode == 0, actual.stdout + actual.stderr
    output = candidate / "Output"
    cube = read_ore_npv_cube(output / "cube.csv.gz")
    ids = [expected.ids.index(t) for t in cube.ids]
    depth = 4 if case_kind == "long" else 2
    assert (cube.dates, cube.samples, cube.depth) == (expected.dates, expected.samples, depth)
    assert cube.store_flows == expected.store_flows == (case_kind == "long")
    np.testing.assert_array_equal(cube.t0_values, expected.t0_values[ids])
    np.testing.assert_allclose(cube.values, expected.values[ids], rtol=0, atol=1e-5)
    if case_kind == "long":
        assert np.any(expected.values[..., 2] > 0) and np.any(expected.values[..., 3] < 0)
        assert expected.values[expected.ids.index("Options-Floor"), :, :, 2].max() > 3000
        assert expected.values[expected.ids.index("Options-Cap"), :, :, 2].max() > 0
    assert _rows(candidate, "npv.csv", ("#TradeId",)) == _rows(native, "npv.csv", ("#TradeId",))
    flows, _ = _matching_cells(candidate, native, "flows.csv", FLOW_KEYS,
        {**FLOW_TOL, "PresentValue": 2e-7, "PresentValue(Base)": 2e-7})
    assert len(flows) == 70
    receipt = json.loads((output / "ingot_original_report_manifest.json").read_text())
    artifact = next(x for x in receipt["artifacts"] if x["name"] in {
        "paired_sticky_date_xva", "paired_actual_date_xva"})
    reports = artifact["output_files"]
    for name in reports:
        if name == "rawcube.csv":
            _matching_cells(candidate, native, name, ("#Id", "DateIndex", "Sample", "Depth"), {"Value": .000101})
        else:
            assert (output / name).read_bytes() == (native / "Output" / name).read_bytes(), name
    before = {name: (output / name).read_bytes() for name in ("cube.csv.gz", "scenariodata.csv.gz")}
    _replay_request(candidate)
    run = _replay(candidate, package)
    assert run.returncode == 255 and "published supported raw reports" in run.stdout
    assert before == {name: (output / name).read_bytes() for name in before}
    for name in reports:
        if name == "rawcube.csv":
            _matching_cells(candidate, native, name, ("#Id", "DateIndex", "Sample", "Depth"), {"Value": .000101})
        else:
            assert (output / name).read_bytes() == (native / "Output" / name).read_bytes(), name


def _replay_request(case):
    entry = case / "Input/ore.xml"
    tree = ET.parse(entry)
    _set(tree.getroot(), "./Analytics/Analytic[@type='simulation']/Parameter[@name='active']", "N")
    analytics = tree.find("./Analytics")
    for name in ("npv", "cashflow"):
        analytics.remove(analytics.find(f"./Analytic[@type='{name}']"))
    tree.write(entry)


def _replay(case, package):
    from .cases import ROOT
    env = dict(os.environ, PYTHONPATH=str(package if package is not None else ROOT / "src"))
    return subprocess.run((sys.executable, "-m", "ingot", "Input/ore.xml"),
                          cwd=case, env=env, capture_output=True, text=True, timeout=120)
