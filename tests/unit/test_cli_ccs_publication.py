"""Cross-currency original CLI routing and binary publication contracts."""
import gzip
import json

import pytest

from ingot.adapters.original_cli_reports import (
    OriginalCliReportBundle, publish_original_cli_reports, select_original_cli_capability,
)

from ingot.adapters.report_inputs.source_calibration_publication import attach_source_calibration_reports
from ingot.reports.market_calibration import MARKET_CALIBRATION_FILENAME
from ingot.reports.market_calibration_full import MARKET_CALIBRATION_CASHFLOWS_FILENAME


def test_mixed_currency_swap_route_requires_active_simulation_and_xva(tmp_path):
    portfolio = tmp_path / "book.xml"
    portfolio.write_text(
        "<Portfolio><Trade id='T'><TradeType>Swap</TradeType><SwapData>"
        "<LegData><Currency>GBP</Currency></LegData>"
        "<LegData><Currency>JPY</Currency></LegData>"
        "</SwapData></Trade></Portfolio>")
    source = tmp_path / "run.xml"
    source.write_text(
        "<ORE><Setup><Parameter name='inputPath'>.</Parameter>"
        "<Parameter name='portfolioFile'>book.xml</Parameter></Setup>"
        "<Analytics>" + "".join(f"<Analytic type='{name}'><Parameter name='active'>Y</Parameter>"
                                "</Analytic>" for name in ("npv", "simulation", "xva"))
        + "</Analytics></ORE>")
    assert select_original_cli_capability(source) == "exposure_ccs_original"
    portfolio.write_text(portfolio.read_text().replace("JPY", "GBP"))
    assert select_original_cli_capability(source) is None


def test_original_publication_preserves_binary_and_text_with_incomplete_manifest(tmp_path):
    source = tmp_path / "run.xml"
    data = gzip.compress(b"test simulation payload")
    bundle = OriginalCliReportBundle(
        "simulation", source, "0" * 64, ("simulation", "curves"),
        {"cube.csv.gz": data, "npv.csv": "NPV\n1\n"}, False, "bounded test",
        ({"name": "curves", "status": "UNSUPPORTED"},))
    output = tmp_path / "output"
    result = publish_original_cli_reports(bundle, output)
    assert result["ordinary_request_complete"] is False
    assert (output / "cube.csv.gz").read_bytes() == data
    assert (output / "npv.csv").read_text() == "NPV\n1\n"
    manifest = json.loads((output / "ingot_original_report_manifest.json").read_text())
    assert manifest["computed_report_files"] == ["cube.csv.gz", "npv.csv"]
    assert manifest["artifacts"][0]["status"] == "UNSUPPORTED"


def _payment_request(section, parameter, token):
    from xml.etree import ElementTree as ET

    from ingot.adapters.report_inputs.ore_request import read_ore_report_request

    root = ET.fromstring(
        "<ORE><Setup/><Analytics>"
        "<Analytic type='simulation'><Parameter name='active'>Y</Parameter></Analytic>"
        "<Analytic type='xva'><Parameter name='active'>Y</Parameter></Analytic>"
        "<Analytic type='cashflow'><Parameter name='active'>Y</Parameter></Analytic>"
        "</Analytics></ORE>"
    )
    block = root.find("Setup" if section == "Setup" else
                      f"Analytics/Analytic[@type='{section}']")
    ET.SubElement(block, "Parameter", name=parameter).text = token
    return read_ore_report_request(root)


def test_ccs_payment_controls_keep_ordinary_and_report_scope_separate():
    from ingot.adapters.ccs_payment_controls import read_ccs_payment_controls

    for parameter in ("includeTodaysCashFlows", "includeReferenceDateEvents"):
        for token in ("Y", "YES", "True", "1"):
            controls = read_ccs_payment_controls(_payment_request("Setup", parameter, token))
            assert controls.ordinary_include_payment_date and controls.exposure_include_payment_date
            assert read_ccs_payment_controls(
                _payment_request("simulation", parameter, token)).exposure_include_payment_date
        for section in ("Setup", "simulation"):
            with pytest.raises(ValueError, match=f"{section}/{parameter} must use a pinned ORE boolean"):
                read_ccs_payment_controls(_payment_request(section, parameter, "maybe"))
            for token in ("", "N", "NO", "false", "0"):
                assert not read_ccs_payment_controls(
                    _payment_request(section, parameter, token)).exposure_include_payment_date
    for token in ("Y", "YES", "True", "1", "", "N", "NO", "false", "0"):
        controls = read_ccs_payment_controls(_payment_request("cashflow", "includePastCashflows", token))
        assert not controls.exposure_include_payment_date
        assert not controls.ordinary_include_payment_date
        assert controls.cashflow_include_past == (token in {"Y", "YES", "True", "1"})
    with pytest.raises(ValueError, match="cashflow/includePastCashflows must use a pinned ORE boolean"):
        read_ccs_payment_controls(_payment_request("cashflow", "includePastCashflows", "maybe"))


@pytest.mark.parametrize(("today", "reference", "expected"), [
    ("", "Y", True), ("N", "Y", False), ("Y", "N", True), ("N", "", False),
])
@pytest.mark.parametrize("simulation_active", ["Y", "N"])
def test_ccs_simulation_today_overrides_reference_even_when_only_xva_active(
    today, reference, expected, simulation_active,
):
    from xml.etree import ElementTree as ET

    from ingot.adapters.ccs_payment_controls import read_ccs_payment_controls
    from ingot.adapters.report_inputs.ore_request import read_ore_report_request

    root = ET.fromstring(
        f"<ORE><Setup/><Analytics><Analytic type='simulation'>"
        f"<Parameter name='active'>{simulation_active}</Parameter>"
        f"<Parameter name='includeTodaysCashFlows'>{today}</Parameter>"
        f"<Parameter name='includeReferenceDateEvents'>{reference}</Parameter>"
        "</Analytic><Analytic type='xva'><Parameter name='active'>Y</Parameter>"
        "</Analytic></Analytics></ORE>")
    assert read_ccs_payment_controls(read_ore_report_request(root)).exposure_include_payment_date is expected




def test_malformed_payment_control_preserves_previous_cli_generation(tmp_path, monkeypatch, capsys):
    from hashlib import sha256
    from types import SimpleNamespace
    from xml.etree import ElementTree as ET

    from ingot.adapters import original_cli_reports
    from ingot.adapters.report_inputs import exposure_ccs_manifest
    from ingot.adapters.report_inputs.ore_request import read_ore_report_request
    from ingot.cli import main

    input_dir = tmp_path / "Input"
    input_dir.mkdir()
    source = input_dir / "ore.xml"
    source.write_text(
        "<ORE><Setup><Parameter name='inputPath'>Input</Parameter>"
        "<Parameter name='outputPath'>Output</Parameter>"
        "<Parameter name='logFile'>log.txt</Parameter></Setup>"
        "<Analytics><Analytic type='npv'><Parameter name='active'>Y</Parameter>"
        "</Analytic></Analytics></ORE>")
    baseline_hash = sha256(source.read_bytes()).hexdigest()
    monkeypatch.setattr(original_cli_reports, "select_original_cli_capability",
                        lambda *args, **kwargs: "exposure_ccs_original")
    with monkeypatch.context() as success:
        success.setattr(original_cli_reports, "_build_ccs", lambda path, **_: OriginalCliReportBundle(
            "exposure_ccs_original", path, baseline_hash, ("npv",), {"npv.csv": "NPV\n42\n"},
            True, "test", ({"name": "npv", "analytic": "npv", "requested": True,
                           "status": "COMPLETE", "output_files": ("npv.csv",)},),
        ))
        assert main([str(source)]) == 0

    output_dir = tmp_path / "Output"
    prior = {f.name: f.read_bytes() for f in output_dir.iterdir()}
    assert "log.txt" in prior and "npv.csv" in prior
    manifest = json.loads(prior["ingot_original_report_manifest.json"])
    assert manifest["complete"] and manifest["source_entrypoint_sha256"] == baseline_hash

    tree = ET.parse(source)
    ET.SubElement(tree.find("Setup"), "Parameter", name="includeTodaysCashFlows").text = "maybe"
    tree.write(source)
    refused_hash = sha256(source.read_bytes()).hexdigest()
    assert refused_hash != baseline_hash
    monkeypatch.setattr(exposure_ccs_manifest, "assemble_exposure_market", lambda path, **_: SimpleNamespace(
        report_request=read_ore_report_request(ET.parse(path).getroot()),
    ))
    capsys.readouterr()

    assert main([str(source)]) == 255
    assert "includeTodaysCashFlows" in capsys.readouterr().out
    # A refused request writes no financial files, manifest or configured log.
    # The preserved manifest describes only the prior, successful source hash.
    assert {f.name: f.read_bytes() for f in output_dir.iterdir()} == prior


@pytest.mark.parametrize(("setup_today", "setup_reference", "sim_today", "ordinary", "exposure"), [
    ("Y", "", "N", True, False),
    ("N", "Y", "", False, False),
    ("", "Y", "", True, True),
    ("", "Y", "N", True, False),
    ("", "", "Y", False, True),
])
def test_ccs_setup_precedence_versus_simulation_override(
    setup_today, setup_reference, sim_today, ordinary, exposure,
):
    from xml.etree import ElementTree as ET

    from ingot.adapters.ccs_payment_controls import read_ccs_payment_controls
    from ingot.adapters.report_inputs.ore_request import read_ore_report_request

    root = ET.fromstring(
        f"<ORE><Setup><Parameter name='includeTodaysCashFlows'>{setup_today}</Parameter>"
        f"<Parameter name='includeReferenceDateEvents'>{setup_reference}</Parameter></Setup>"
        f"<Analytics><Analytic type='simulation'><Parameter name='active'>Y</Parameter>"
        f"<Parameter name='includeTodaysCashFlows'>{sim_today}</Parameter></Analytic>"
        "</Analytics></ORE>")
    controls = read_ccs_payment_controls(read_ore_report_request(root))
    assert controls.ordinary_include_payment_date is ordinary
    assert controls.exposure_include_payment_date is exposure


def test_saved_cube_inputs_are_never_retired_or_overwritten(tmp_path):
    from dataclasses import replace

    source = tmp_path / "run.xml"
    output = tmp_path / "Output"
    cubes = {"cube.csv.gz": b"frozen cube", "scenario.csv.gz": b"frozen scenario"}
    producer = OriginalCliReportBundle(
        "simulation", source, "0" * 64, ("simulation",),
        {**cubes, "obsolete.csv": "old"}, True, "producer")
    publish_original_cli_reports(producer, output)
    replay = OriginalCliReportBundle(
        "replay", source, "0" * 64, ("xva",), {"xva.csv": "new"}, False, "replay",
        protected_input_names=tuple(cubes))
    for _ in range(2):
        publish_original_cli_reports(replay, output)
        assert {name: (output / name).read_bytes() for name in cubes} == cubes
        assert not (output / "obsolete.csv").exists()
    with pytest.raises(ValueError, match="cannot publish over a protected input"):
        publish_original_cli_reports(replace(replay, reports={"CUBE.csv.gz": "overlap"}), output)
    assert {name: (output / name).read_bytes() for name in cubes} == cubes

    from types import SimpleNamespace
    from xml.etree import ElementTree as ET
    from ingot.adapters.ore_cli_publication import _plan_ordinary_publication

    dispatch = SimpleNamespace(capability="original_cli_reports", request=None,
                               prepared_result=replay)
    root = ET.fromstring(
        "<ORE><Setup/><Logging>"
        "<Parameter name='logFile'>scenario.csv.gz</Parameter></Logging></ORE>")
    with pytest.raises(ValueError, match="planned output files collide"):
        _plan_ordinary_publication(source, dispatch, root=root)
