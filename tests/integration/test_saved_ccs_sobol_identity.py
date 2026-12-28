"""Pinned native regular and paired replay must reject stale Sobol options."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from xml.etree import ElementTree as ET

import pytest

from ingot.ore_definitions.simulation_artifacts import read_ore_npv_cube


@pytest.mark.parametrize("paired", [False, True], ids=["regular", "paired"])
def test_native_saved_ccs_rejects_each_stale_sobol_setting_without_publication(tmp_path, paired):
    variable = "INGOT_CCS_NOLAG_BASE_ORACLE" if paired else "INGOT_CCS_REGULAR_SOBOL_ORACLE"
    fixture = os.environ.get(variable)
    if not fixture:
        pytest.skip(f"set {variable} to the pinned ORE in-memory output fixture")
    examples = Path(fixture) / "ActualPairBoth/Examples" if paired else Path(fixture)
    for relative in ("Input", "Case/Input"):
        shutil.copytree(examples / relative, tmp_path / relative)
    native = examples / "Case/Output"
    case, output = tmp_path / "Case", tmp_path / "Case/Output"
    output.mkdir()
    for name in ("cube.csv.gz", "scenariodata.csv.gz"):
        shutil.copyfile(native / name, output / name)
    cube = read_ore_npv_cube(output / "cube.csv.gz")
    header = ET.fromstring(cube.scenario_generator_xml)
    assert (header.findtext("./Parameters/Sequence"), header.findtext("./Parameters/Ordering"),
            header.findtext("./Parameters/DirectionIntegers")) == ("SobolBrownianBridge", "Steps", "JoeKuoD7")

    entry = case / "Input/pilot.xml"
    tree = ET.parse(entry)
    tree.find("./Analytics/Analytic[@type='simulation']/Parameter[@name='active']").text = "N"
    tree.write(entry)
    config = case / "Input/simulation_ccs.xml"
    initial = config.read_bytes()

    def run():
        return subprocess.run([sys.executable, "-m", "ingot", "Input/pilot.xml"], cwd=case,
                              capture_output=True, text=True, timeout=90)

    def snapshot():
        return {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}

    ok = run()
    assert ok.returncode == 255 and "published supported raw reports" in ok.stdout, ok.stdout + ok.stderr
    manifest = json.loads((output / "ingot_original_report_manifest.json").read_bytes())
    assert len(manifest["computed_report_files"]) == 9
    for name in manifest["computed_report_files"]:
        assert (output / name).read_bytes() == (native / name).read_bytes(), name
    prior = snapshot()

    for field, stale in (("Ordering", "Factors"), ("DirectionIntegers", "JoeKuoD5")):
        root = ET.fromstring(initial)
        parameters = root.find("Parameters")
        value = parameters.find(field)
        if value is None:
            value = ET.SubElement(parameters, field)
        value.text = stale
        ET.ElementTree(root).write(config)
        refused = run()
        assert refused.returncode == 255 and f"Sobol {field} differs" in refused.stdout
        assert "published supported raw reports" not in refused.stdout
        assert snapshot() == prior
