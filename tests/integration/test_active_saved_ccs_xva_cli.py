"""Active saved replay must match the pinned native in-memory golden reports."""
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET
import json
import os
import shutil
import subprocess
import sys

import pytest


def _run(command, case):
    return subprocess.run([*command, "Input/ore.xml"], cwd=case,
                          capture_output=True, text=True, timeout=90)


def test_active_saved_ccs_matches_native_in_memory(tmp_path):
    source = os.environ.get("INGOT_SAVED_CCS_PRODUCER")
    ore = os.environ.get("INGOT_STANDALONE_CCS_ORE_BIN")
    if not (source and ore):
        pytest.skip("set paths to a pinned native CCS producer and ORE executable")
    examples = {key: tmp_path / key / "Examples" for key in ("native", "ingot")}
    for ex in examples.values():
        for name in ("Input", "Case/Input"):
            shutil.copytree(Path(source) / name, ex / name)
        case = ex / "Case"
        (case / "Output").mkdir()
        entry = case / "Input/ore.xml"
        tree = ET.parse(entry)
        analytics = tree.find("Analytics")
        for node in tuple(analytics):
            if node.get("type") not in {"simulation", "xva"}:
                analytics.remove(node)
            elif node.get("type") == "xva":
                for key, val in (("dva", "Y"), ("dvaName", "BANK"),
                                 ("calculationType", "Symmetric"), ("MporMode", "ActualDate")):
                    param = node.find(f"./Parameter[@name='{key}']")
                    if param is None:
                        param = ET.SubElement(node, "Parameter", name=key)
                    param.text = val
        tree.write(entry)
        file = case / "Input/netting.xml"
        tree = ET.parse(file)
        csa = next(n for n in tree.findall("NettingSet") if n.findtext("NettingSetId") == "CPTY_A")
        csa.find("ActiveCSAFlag").text = "true"
        csa.find("CSADetails/MarginPeriodOfRisk").text = "2W"
        tree.write(file)

    native, ingot = (ex / "Case" for ex in examples.values())
    entry = ingot / "Input/ore.xml"
    assert entry.read_bytes() == (native / "Input/ore.xml").read_bytes()
    expected = _run([ore], native)
    assert expected.returncode == 0 and "ORE done." in expected.stdout, expected.stdout + expected.stderr
    tree = ET.parse(entry)
    tree.find("./Analytics/Analytic[@type='simulation']/Parameter[@name='active']").text = "N"
    tree.write(entry)
    output = ingot / "Output"
    saved = {name: (native / "Output" / name).read_bytes()
             for name in ("cube.csv.gz", "scenariodata.csv.gz")}
    for name, content in saved.items():
        (output / name).write_bytes(content)

    cli = [sys.executable, "-m", "ingot"]
    result = _run(cli, ingot)
    assert result.returncode == 255 and "published supported raw reports" in result.stdout, result.stdout + result.stderr
    manifest = json.loads((output / "ingot_original_report_manifest.json").read_text())
    xva = next(a for a in manifest["artifacts"] if a["name"] == "xva")
    assert xva["input_sha256"] == {name: sha256(value).hexdigest() for name, value in saved.items()}
    reports = set(manifest["computed_report_files"])
    assert len(reports) == 9 and "colva_nettingset_CPTY_A.csv" in reports
    assert not manifest["complete"]
    for name in reports:
        assert (output / name).read_bytes() == (native / "Output" / name).read_bytes(), name
    assert b",6.37,29.87," in (output / "xva.csv").read_bytes()
    assert b"-64.2242" in (output / "netcube.csv").read_bytes()

    snapshot = {name: (output / name).read_bytes() for name in reports | saved.keys()}
    tree.find("./Analytics/Analytic[@type='xva']/Parameter[@name='calculationType']").text = "AsymmetricCVA"
    tree.write(entry)
    result = _run(cli, ingot)
    assert result.returncode == 255 and "active CSA is not supported" in result.stdout
    assert snapshot == {name: (output / name).read_bytes() for name in snapshot}


    # Profile flags govern publication, not CVA, DVA or collateral itself.
    xva_node = tree.find("./Analytics/Analytic[@type='xva']")
    xva_node.find("./Parameter[@name='calculationType']").text = "Symmetric"
    xva_node.find("./Parameter[@name='exposureProfiles']").text = "N"
    xva_node.find("./Parameter[@name='exposureProfilesByTrade']").text = "YES"
    tree.write(entry)
    result = _run(cli, ingot)
    assert result.returncode == 255 and "published supported raw reports" in result.stdout
    for name, expected in snapshot.items():
        if name.startswith(("exposure_nettingset_", "colva_nettingset_", "cva_sensitivity_nettingset_")):
            assert not (output / name).exists()
        else:
            assert (output / name).read_bytes() == expected
