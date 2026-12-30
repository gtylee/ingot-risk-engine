"""Explicit CPU Torch source routing, source provenance and fail-closed scope."""
from hashlib import sha256
import json
import shutil
import sys
from xml.etree import ElementTree as ET

import pytest

from ingot.cli import main
from tests.fixtures.test_source_roots import NATIVE_EXAMPLES


def test_torch_source_cli_rejects_unsupported_without_publishing(tmp_path, capsys):
    input_dir = tmp_path / "Input"
    input_dir.mkdir()
    (input_dir / "book.xml").write_text("<Portfolio><Trade id='S'><TradeType>Swap</TradeType>"
        "<SwapData><LegData><Currency>GBP</Currency></LegData>"
        "<LegData><Currency>GBP</Currency></LegData></SwapData></Trade></Portfolio>")
    source = tmp_path / "ore.xml"
    source.write_text("<ORE><Setup><Parameter name='inputPath'>Input</Parameter>"
        "<Parameter name='portfolioFile'>book.xml</Parameter>"
        "<Parameter name='outputPath'>Output</Parameter></Setup><Analytics>"
        "<Analytic type='npv'><Parameter name='active'>Y</Parameter></Analytic>"
        "</Analytics></ORE>")
    before = "torch" in sys.modules
    assert main([str(source), "--scenario-backend", "torch-cpu"]) == 255
    assert "supports only configured CCS-containing swap portfolios" in capsys.readouterr().out
    assert not (tmp_path / "Output").exists()
    assert ("torch" in sys.modules) is before


def _raw_source_case(tmp_path):
    native = NATIVE_EXAMPLES / "Exposure" / "Input"
    if not (native / "ore_ccs.xml").is_file():
        pytest.skip("pinned ORE raw-exposure source unavailable")
    shared = tmp_path / "Examples" / "Input"
    case = tmp_path / "Examples" / "Case" / "Input"
    case.mkdir(parents=True)
    shutil.copytree(NATIVE_EXAMPLES / "Input", shared)
    for filename in ("ore_ccs.xml", "portfolio_ccs.xml", "simulation_ccs.xml", "netting.xml"):
        shutil.copyfile(native / filename, case / filename)
    # A derived, low-sample report fixture retains the genuine selected market
    # and model inputs. 31 paths deliberately exercise ORE's half-up PFE rank.
    sim = ET.parse(case / "simulation_ccs.xml")
    sim.find("./Parameters/Samples").text = "31"
    sim.write(case / "simulation_ccs.xml")
    source = case / "ore_ccs.xml"
    config = ET.parse(source)
    # This derived case tests the backend and transport, not calendar overrides.
    # The stock file has effective adjustments and a separate refusal test.
    setup = config.find("./Setup")
    setup.remove(setup.find("./Parameter[@name='calendarAdjustment']"))
    config.find("./Analytics/Analytic[@type='curves']/Parameter[@name='active']").text = "N"
    config.find("./Setup/Parameter[@name='outputPath']").text = "Output"
    config.write(source)
    return source, case.parent / "Output"


def _source_hashes(case):
    return {str(path.relative_to(case.parent.parent.parent)): sha256(path.read_bytes()).hexdigest()
            for root in (case.parent, case.parent.parent.parent / "Input")
            for path in root.rglob("*") if path.is_file()}


def test_torch_source_cli_publishes_independent_source_report_parity(tmp_path):
    pytest.importorskip("torch")
    source, output = _raw_source_case(tmp_path)
    before = _source_hashes(source)
    assert main([str(source)]) == 0
    reference = {p.name: p.read_bytes() for p in output.iterdir()
                 if p.name not in {"log.txt", "ingot_original_report_manifest.json"}}
    assert main([str(source), "--scenario-backend", "torch-cpu"]) == 0
    assert before == _source_hashes(source)
    manifest = json.loads((output / "ingot_original_report_manifest.json").read_text())
    assert manifest["complete"] is True
    backend = next(row for row in manifest["artifacts"] if row["name"] == "scenario_backend")
    assert (backend["backend"], backend["device"], backend["dtype"]) == ("torch-cpu", "cpu", "float64")
    assert backend["source_sha256"]["portfolioFile"] == sha256(source.with_name("portfolio_ccs.xml").read_bytes()).hexdigest()
    assert {p.name for p in output.iterdir()} - {"log.txt", "ingot_original_report_manifest.json"} == set(reference)
    # Every published native-format artifact must be byte-identical on this
    # exact source, including PFE, compressed cube/scenarios and XVA.
    for name, data in reference.items():
        assert (output / name).read_bytes() == data, name


def test_torch_source_cli_active_csa_fails_closed(tmp_path, capsys):
    source, output = _raw_source_case(tmp_path)
    netting = ET.parse(source.with_name("netting.xml"))
    definition = next(node for node in netting.findall("NettingSet")
                      if node.findtext("NettingSetId") == "CPTY_A")
    definition.find("ActiveCSAFlag").text = "true"
    definition.find("CSADetails/MarginPeriodOfRisk").text = "1W"
    netting.write(source.with_name("netting.xml"))
    config = ET.parse(source)
    xva = config.find("./Analytics/Analytic[@type='xva']")
    ET.SubElement(xva, "Parameter", name="calculationType").text = "Symmetric"
    config.write(source)
    assert main([str(source), "--scenario-backend", "torch-cpu"]) == 255
    assert "inactive CSA only" in capsys.readouterr().out
    assert not output.exists()
