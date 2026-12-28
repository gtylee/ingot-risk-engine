"""Paired-closeout native CCS transport replay, opt-in with pinned fixtures."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from ingot.ore_definitions.simulation_artifacts import read_ore_npv_cube


@pytest.mark.parametrize("root,variant,expected", [
    ("INGOT_CCS_NOLAG_BASE_ORACLE", "ActualPairBoth", b",1540.54,2036.91,"),
    ("INGOT_CCS_NOLAG_BASE_ORACLE", "StickyPairNone", b",1424.53,1966.54,"),
    ("INGOT_CCS_NOLAG_FLOWS_ORACLE", "BothPay", b",1278.84,1792.34,"),
    ("INGOT_CCS_NOLAG_FLOWS_ORACLE", "NonePay", b",1192.80,1780.37,"),
    ("INGOT_CCS_NOLAG_FLOWS_ORACLE", "WePay", b",8884.52,1766.73,"),
    ("INGOT_CCS_NOLAG_FLOWS_ORACLE", "TheyPay", b",1177.60,14653.73,"),
])
def test_saved_ccs_paired_closeout_and_gap_reports(tmp_path, root, variant, expected):
    oracle = os.environ.get(root)
    if not oracle:
        pytest.skip("provide independent pinned ORE NoLag in-memory producer and reports")
    native_examples = Path(oracle) / variant / "Examples"
    native_output = native_examples / "Case/Output"
    examples = tmp_path / "Examples"
    case, output = examples / "Case", examples / "Case/Output"
    shutil.copytree(native_examples / "Input", examples / "Input")
    shutil.copytree(native_examples / "Case/Input", case / "Input")
    output.mkdir()
    transports = ("cube.csv.gz", "scenariodata.csv.gz")
    for name in transports:
        shutil.copyfile(native_output / name, output / name)
    cube = read_ore_npv_cube(output / transports[0])
    with_flows = root == "INGOT_CCS_NOLAG_FLOWS_ORACLE"
    assert cube.depth == (4 if with_flows else 2)
    if with_flows:
        assert np.count_nonzero(cube.values[..., 2] > 0) == 4
        assert np.count_nonzero(cube.values[..., 3] < 0) == 4
    source = case / "Input/pilot.xml"
    request = ET.parse(source)
    request.find("./Analytics/Analytic[@type='simulation']/Parameter[@name='active']").text = "N"
    request.write(source)
    cli = (sys.executable, "-m", "ingot", "Input/pilot.xml")
    result = subprocess.run(cli, cwd=case, capture_output=True, text=True, timeout=90)
    assert result.returncode == 255 and "published supported raw reports" in result.stdout
    manifest_name = "ingot_original_report_manifest.json"
    manifest = json.loads((output / manifest_name).read_text())
    assert manifest["complete"] is False
    assert "NoLag" in manifest["scope"]
    assert len(manifest["computed_report_files"]) == 9
    assert expected in (output / "xva.csv").read_bytes().splitlines()[1]
    for name in manifest["computed_report_files"]:
        assert (output / name).read_bytes() == (native_output / name).read_bytes(), name
    xva = next(a for a in manifest["artifacts"] if a["name"] == "xva")
    assert xva["input_sha256"] == {name: sha256((native_output / name).read_bytes()).hexdigest()
                                   for name in transports}

    if variant in {"StickyPairNone", "ActualPairBoth"}:
        snapshots = {name: (output / name).read_bytes()
                     for name in {*transports, *manifest["computed_report_files"], manifest_name}}
        if variant == "StickyPairNone":
            request.find("./Analytics/Analytic[@type='xva']/Parameter[@name='mporCashFlowMode']").text = "BothPay"
            request.write(source)
            diagnostic = "flow storage or payment mode"
        else:
            simulation = case / "Input/simulation_ccs.xml"
            config = ET.parse(simulation)
            config.find("./Parameters/CloseOutLag").text = "1W"
            config.write(simulation)
            diagnostic = "bound paired two-week closeout grid"
        refused = subprocess.run(cli, cwd=case, capture_output=True, text=True, timeout=90)
        assert refused.returncode == 255 and diagnostic in refused.stdout
        assert snapshots == {name: (output / name).read_bytes() for name in snapshots}
