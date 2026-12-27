"""Pinned native three-trade producer, consumed without rerunning simulation."""
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET
import json
import os
import shutil
import subprocess
import sys

import pytest

from ingot.adapters.original_cli_reports import select_original_cli_capability
from ingot.adapters.original_cli_publisher import MANIFEST_FILENAME
from ingot.reports.publication import publish_report_generation


def _run(case, executable):
    return subprocess.run([*executable, "Input/ore.xml"], cwd=case,
                          text=True, capture_output=True, timeout=90)


def test_saved_ccs_dispatch_does_not_claim_unknown_xva(tmp_path):
    inputs = tmp_path / "Input"
    inputs.mkdir()
    (inputs / "book.xml").write_text(
        "<Portfolio><Trade id='ccs'><TradeType>Swap</TradeType><SwapData>"
        "<LegData><Currency>USD</Currency></LegData><LegData><Currency>EUR</Currency></LegData>"
        "</SwapData></Trade></Portfolio>")
    entry = inputs / "ore.xml"
    setup = "<Setup><Parameter name='portfolioFile'>book.xml</Parameter></Setup>"
    xva = "<Analytic type='xva'><Parameter name='active'>Y</Parameter></Analytic>"
    sim = "<Analytic type='simulation'><Parameter name='active'>N</Parameter></Analytic>"
    for analytics, expected in ((xva, None), (xva + sim, "exposure_ccs_saved_xva")):
        entry.write_text(f"<ORE>{setup}<Analytics>{analytics}</Analytics></ORE>")
        assert select_original_cli_capability(entry) == expected


@pytest.mark.parametrize("dva", [False, True])
def test_saved_ccs_xva_matches_pinned_native_on_identical_transport(tmp_path, dva):
    producer_path = os.environ.get("INGOT_SAVED_CCS_PRODUCER")
    oracle_bin = os.environ.get("INGOT_STANDALONE_CCS_ORE_BIN")
    if not (producer_path and oracle_bin):
        pytest.skip("set paths to a pinned native CCS producer and ORE executable")
    producer = Path(producer_path)
    original = producer / "Case"
    documents = [tmp_path / side / "Examples" for side in ("native", "ingot")]
    artifacts = ("cube.csv.gz", "scenariodata.csv.gz")
    for doc in documents:
        for sub in ("Input", "Case/Input"):
            shutil.copytree(producer / sub, doc / sub)
        case = doc / "Case"
        output = case / "Output"
        output.mkdir()
        for name in artifacts:
            shutil.copyfile(original / "Output" / name, output / name)
        xml = case / "Input/ore.xml"
        tree = ET.parse(xml)
        analytics = tree.find("Analytics")
        for node in tuple(analytics):
            if node.get("type") == "simulation":
                node.find("./Parameter[@name='active']").text = "N"
            elif node.get("type") == "xva":
                if dva:
                    ET.SubElement(node, "Parameter", name="dva").text = "Y"
                    ET.SubElement(node, "Parameter", name="dvaName").text = "BANK"
            else:
                analytics.remove(node)
        tree.write(xml)
    native, ingot = (doc / "Case" for doc in documents)
    assert (native / "Input/ore.xml").read_bytes() == (ingot / "Input/ore.xml").read_bytes()
    saved = {f: (ingot / "Output" / f).read_bytes() for f in artifacts}
    assert saved == {f: (native / "Output" / f).read_bytes() for f in artifacts}
    result = _run(native, [oracle_bin])
    assert result.returncode == 0 and "ORE done." in result.stdout, result.stdout + result.stderr
    out = ingot / "Output"
    publish_report_generation(
        {**saved, "obsolete_report.csv": "old\n"}, out, manifest_name=MANIFEST_FILENAME,
        schema="ingot-original-cli-report-manifest-v2", metadata={"complete": True},
    )
    assert json.loads((out / MANIFEST_FILENAME).read_text())["computed_report_files"] == [
        *saved, "obsolete_report.csv"]
    for _ in range(2):
        result = _run(ingot, [sys.executable, "-m", "ingot"])
        assert result.returncode == 255 and "remains incomplete" in result.stdout, result.stdout + result.stderr
        assert saved == {f: (out / f).read_bytes() for f in artifacts}
    assert not (out / "obsolete_report.csv").exists()
    manifest = json.loads((out / "ingot_original_report_manifest.json").read_text())
    assert next(a for a in manifest["artifacts"] if a["name"] == "xva")["input_sha256"] == {
        f: sha256(data).hexdigest() for f, data in saved.items()}
    assert manifest["capability"] == "exposure_ccs_saved_xva" and manifest["complete"] is False
    reports = {"xva.csv", "rawcube.csv", "netcube.csv", *(
        p.name for p in (native / "Output").glob("exposure_*.csv"))}
    assert len(reports) == 7 and set(manifest["computed_report_files"]) == reports
    for name in reports:
        content = (out / name).read_bytes()
        assert content == (native / "Output" / name).read_bytes(), name
        if not dva:
            assert content == (original / "Output" / name).read_bytes(), name
    if dva:
        assert b",14426.20,56757.25," in (out / "xva.csv").read_bytes()
    assert saved == {f: (out / f).read_bytes() for f in artifacts}

    # Report and cube bytes survive refusals: one missing cube, one attempted
    # overwrite and an unsupported active collateral agreement.
    if not dva:
        snapshot = {f: (out / f).read_bytes() for f in reports | {"ingot_original_report_manifest.json"}}
        scenario = out / artifacts[1]
        scenario.rename(out / "temporarily-away")
        missing = _run(ingot, [sys.executable, "-m", "ingot"])
        assert "regular bounded files" in missing.stdout and missing.returncode == 255
        (out / "temporarily-away").rename(scenario)
        xml = ingot / "Input/ore.xml"
        original_xml = xml.read_bytes()
        tree = ET.parse(xml)
        tree.find("./Analytics/Analytic[@type='xva']/Parameter[@name='rawCubeOutputFile']").text = artifacts[0]
        tree.write(xml)
        overwrite = _run(ingot, [sys.executable, "-m", "ingot"])
        assert "cannot publish over an input cube" in overwrite.stdout and overwrite.returncode == 255
        xml.write_bytes(original_xml)
        tree = ET.parse(xml)
        ET.SubElement(ET.SubElement(tree.getroot(), "Logging"),
                      "Parameter", name="logFile").text = artifacts[1]
        tree.write(xml)
        log_collision = _run(ingot, [sys.executable, "-m", "ingot"])
        assert log_collision.returncode == 255
        assert "planned output files collide" in log_collision.stdout
        xml.write_bytes(original_xml)
        netting = ingot / "Input/netting.xml"
        original_netting = netting.read_bytes()
        netting_tree = ET.parse(netting)
        for node in netting_tree.findall("./NettingSet"):
            if node.findtext("NettingSetId") == "CPTY_A":
                node.find("ActiveCSAFlag").text = "true"
                break
        netting_tree.write(netting)
        collateral = _run(ingot, [sys.executable, "-m", "ingot"])
        assert "active CCS CSA" in collateral.stdout or "active CSA is not supported" in collateral.stdout
        assert collateral.returncode == 255
        netting.write_bytes(original_netting)
        assert snapshot == {f: (out / f).read_bytes() for f in snapshot}
        assert saved == {f: (out / f).read_bytes() for f in artifacts}


        # Effective calendar changes are CLI-only. Isolate this API publication
        # check from the original-calendar comparison above.
        tree = ET.parse(xml)
        setup = tree.find("Setup")
        setup.remove(setup.find("./Parameter[@name='calendarAdjustment']"))
        tree.write(xml)
        publish_report_generation(
            saved, out, manifest_name=MANIFEST_FILENAME,
            schema="ingot-original-cli-report-manifest-v2", metadata={"complete": True},
        )
        api = [sys.executable, "-c",
               "from pathlib import Path; import sys; from ingot.engine import run; "
               "assert run(Path(sys.argv[1]))['ordinary_request_complete'] is False"]
        result = _run(ingot, api)
        assert result.returncode == 0, result.stdout + result.stderr
        assert saved == {f: (out / f).read_bytes() for f in artifacts}
