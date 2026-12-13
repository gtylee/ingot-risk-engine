"""CCS XVA must not flatten close-out observations into its default cube."""
import json
import os
import shutil
from xml.etree import ElementTree as ET

import pytest

from .active_mixed_stress_cases import stage_active_mixed
from .cases import _execute, original_sources


pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                                reason="fresh native source comparison is opt-in")


def test_ccs_rejects_explicit_zero_and_positive_paired_grid_without_losing_npv_flows(
    original_sources, tmp_path,
):
    root = tmp_path / "unpaired"
    case, _ = stage_active_mixed(original_sources, root, variant="swaps16", samples=4)
    sim_file = case / "Input/simulation_ccs.xml"
    assert ET.parse(sim_file).find("./Parameters/CloseOutLag") is None
    normal = _execute(case)
    assert normal.returncode == 0, normal.stdout + normal.stderr
    output = case / "Output"
    normal_receipt = json.loads((output / "ingot_original_report_manifest.json").read_text())
    assert normal_receipt["complete"] and normal_receipt["core_analytics_complete"]
    assert (output / "xva.csv").is_file() and (output / "rawcube.csv").is_file()
    ordinary = {file: (output / file).read_bytes() for file in ("npv.csv", "flows.csv")}
    for lag in ("0D", "2W"):
        branch = tmp_path / lag
        shutil.copytree(root, branch, ignore=shutil.ignore_patterns("Output", "run.log"))
        paired = branch / case.relative_to(root)
        sim_file = paired / "Input/simulation_ccs.xml"
        tree = ET.parse(sim_file)
        params = tree.find("./Parameters")
        ET.SubElement(params, "CloseOutLag").text = lag
        ET.SubElement(params, "MporMode").text = "StickyDate"
        tree.write(sim_file, encoding="utf-8", xml_declaration=True)
        result = _execute(paired)
        assert result.returncode != 0, result.stdout + result.stderr
        output = paired / "Output"
        receipt = json.loads((output / "ingot_original_report_manifest.json").read_text())
        assert receipt["capability"] == "exposure_ccs_original"
        assert not receipt["complete"] and not receipt["core_analytics_complete"]
        artifacts = {item["name"]: item for item in receipt["artifacts"]}
        for name in ("simulation", "xva"):
            assert artifacts[name]["status"] == "UNSUPPORTED"
            assert artifacts[name]["blockers"] == ["paired close-out grids are unsupported for source CCS XVA"]
        for file in ("xva.csv", "rawcube.csv", "netcube.csv", "cube.csv.gz", "scenariodata.csv.gz"):
            assert not (output / file).exists()
        assert {file: (output / file).read_bytes() for file in ordinary} == ordinary
