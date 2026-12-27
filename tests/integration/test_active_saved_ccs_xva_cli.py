"""Active saved replay must match the pinned native in-memory golden reports."""
from hashlib import sha256
import gzip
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


def _stage_active(tmp_path):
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

    return ore, *(ex / "Case" for ex in examples.values())


def test_active_saved_ccs_matches_native_in_memory(tmp_path):
    ore, native, ingot = _stage_active(tmp_path)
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
    tree.find("./Analytics/Analytic[@type='xva']/Parameter[@name='calculationType']").text = "NoLag"
    tree.write(entry)
    result = _run(cli, ingot)
    assert result.returncode == 255 and "active CCS CSA requires calculationType" in result.stdout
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

def test_saved_signed_mpor_flows_match_all_native_payment_modes(tmp_path):
    ore, native, ingot = _stage_active(tmp_path)
    producer = native / "Input/ore.xml"
    entry = ET.parse(producer)
    simulation = entry.find("./Analytics/Analytic[@type='simulation']")
    ET.SubElement(simulation, "Parameter", name="storeFlows").text = "Y"
    entry.write(producer)
    sim_file = native / "Input/simulation_ccs.xml"
    settings = ET.parse(sim_file)
    settings.find("./Parameters/Samples").text = "4"
    mpor = settings.find("./Parameters/MporMode")
    if mpor is None:
        mpor = ET.SubElement(settings.find("Parameters"), "MporMode")
    mpor.text = "ActualDate"
    settings.write(sim_file)

    output = native / "Output"
    result = _run([ore], native)
    assert result.returncode == 0 and "ORE done." in result.stdout, result.stdout + result.stderr
    cube = (output / "cube.csv.gz").read_bytes()
    scenarios = (output / "scenariodata.csv.gz").read_bytes()
    compressed = scenarios.startswith(b"\x1f\x8b")
    data = gzip.decompress(scenarios) if compressed else scenarios
    header = b"#date,sample,key,value\n"
    assert data.count(header) == 1
    padded = data.replace(header, header + b"\n", 1)
    restored_input = gzip.compress(padded, mtime=0) if compressed else padded
    assert padded.replace(header + b"\n", header, 1) == data
    # Native needs a padding line to keep its loader from dropping the first
    # data row. Ingot consumes the canonical original, never the padded copy.
    entry.find("./Analytics/Analytic[@type='simulation']/Parameter[@name='active']").text = "N"
    analytic = entry.find("./Analytics/Analytic[@type='xva']")
    flag = ET.SubElement(analytic, "Parameter", name="mporCashFlowMode")
    shutil.copyfile(sim_file, ingot / "Input/simulation_ccs.xml")
    shutil.copyfile(native / "Input/netting.xml", ingot / "Input/netting.xml")
    native_output = native / "Replay"
    native_output.mkdir()
    entry.find("./Setup/Parameter[@name='outputPath']").text = "Replay"

    native_totals = {
        "BothPay": b",0.54,30.54,",
        "NonePay": b",998.30,1864.45,",
        "WePay": b",11396.40,22.18,",
        "TheyPay": b",0.35,18918.33,",
    }
    expected_names = {p.name for p in output.glob("exposure_*.csv")} | {
        "xva.csv", "rawcube.csv", "netcube.csv",
        "colva_nettingset_CPTY_A.csv", "cva_sensitivity_nettingset_CPTY_A.csv"}
    native_collateral = (output / "colva_nettingset_CPTY_A.csv").read_bytes()
    raw_cube = (output / "rawcube.csv").read_bytes()
    assert len(expected_names) == 9
    py = [sys.executable, "-m", "ingot"]
    for mode, expected in native_totals.items():
        flag.text = mode
        for case, payload in ((native, restored_input), (ingot, scenarios)):
            entry.write(case / "Input/ore.xml")
            directory = case / "Replay"
            directory.mkdir(exist_ok=True)
            (directory / "cube.csv.gz").write_bytes(cube)
            (directory / "scenariodata.csv.gz").write_bytes(payload)
        reference = _run([ore], native)
        assert reference.returncode == 0 and "ORE done." in reference.stdout, reference.stdout + reference.stderr
        candidate = _run(py, ingot)
        assert candidate.returncode == 255 and "published supported raw reports" in candidate.stdout
        out = ingot / "Replay"
        assert (out / "cube.csv.gz").read_bytes() == cube
        assert (out / "scenariodata.csv.gz").read_bytes() == scenarios
        assert (out / "rawcube.csv").read_bytes() == raw_cube
        assert (out / "colva_nettingset_CPTY_A.csv").read_bytes() == native_collateral
        assert expected in (out / "xva.csv").read_bytes().splitlines()[1]
        for name in expected_names:
            assert (out / name).read_bytes() == (native_output / name).read_bytes(), (mode, name)
    # Same frozen paths; unequal pay/receive terms and both CSA sides exercised.
    for case in (native, ingot):
        netting = case / "Input/netting.xml"
        terms = ET.parse(netting)
        details = next(
            n for n in terms.findall("NettingSet") if n.findtext("NettingSetId") == "CPTY_A"
        ).find("CSADetails")
        for tag, value in (
            ("ThresholdPay", "100000"), ("ThresholdReceive", "250000"),
            ("MinimumTransferAmountPay", "15000"), ("MinimumTransferAmountReceive", "30000"),
        ):
            details.find(tag).text = value
        terms.write(netting)
    flag.text = "NonePay"
    calculation = analytic.find("./Parameter[@name='calculationType']")
    for mode, expected in (
        ("Symmetric", b",3410.27,4321.90,"),
        ("AsymmetricCVA", b",3414.49,4316.21,"),
        ("AsymmetricDVA", b",3408.95,4321.39,"),
    ):
        calculation.text = mode
        for case in (native, ingot):
            entry.write(case / "Input/ore.xml")
        reference = _run([ore], native)
        assert reference.returncode == 0 and "ORE done." in reference.stdout, reference.stdout + reference.stderr
        candidate = _run(py, ingot)
        assert candidate.returncode == 255 and "published supported raw reports" in candidate.stdout
        out = ingot / "Replay"
        assert (out / "cube.csv.gz").read_bytes() == cube
        assert (out / "scenariodata.csv.gz").read_bytes() == scenarios
        assert expected in (out / "xva.csv").read_bytes().splitlines()[1]
        for name in expected_names:
            assert (out / name).read_bytes() == (native_output / name).read_bytes(), (mode, name)
    snapshot = (ingot / "Replay/xva.csv").read_bytes()
    entry.find("./Analytics/Analytic[@type='simulation']/Parameter[@name='storeFlows']").text = "N"
    entry.write(ingot / "Input/ore.xml")
    refused = _run(py, ingot)
    assert refused.returncode == 255 and "stored-default-PV layout" in refused.stdout
    assert (ingot / "Replay/xva.csv").read_bytes() == snapshot
