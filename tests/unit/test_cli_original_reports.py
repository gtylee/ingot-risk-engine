"""Ordinary CLI publication tests over raw ORE entrypoints."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

import pytest

from ingot import cli as cli_module
from ingot.adapters.original_cli_reports import (
    OriginalCliReportBundle, select_original_cli_capability,
)
from ingot.cli import main
from ingot.engine import EngineCapabilityDispatch, EngineCapabilityStatus


EXAMPLES = Path("/private/tmp/pythonore-e2dff507c/Examples")


def _stage(tmp_path: Path, relative: str) -> Path:
    if not EXAMPLES.joinpath(relative).is_file() or not (EXAMPLES / "Input").is_dir():
        pytest.skip("pinned raw PythonORE ORE examples are unavailable")
    examples = tmp_path / "Examples"
    shutil.copytree(EXAMPLES / "Input", examples / "Input")
    case_name, _input_name, xml_name = relative.split("/")
    input_target = examples / case_name / "Input"
    shutil.copytree(EXAMPLES / case_name / "Input", input_target)
    return input_target / xml_name


def _assert_partial_cli(ore_xml: Path, expected_files: tuple[str, ...], capsys) -> None:
    assert main([str(ore_xml)]) == 255
    case_root = ore_xml.parent.parent
    root = ET.parse(ore_xml).getroot()
    configured_output = Path(root.findtext("./Setup/Parameter[@name='outputPath']", "Output"))
    output_dir = configured_output if configured_output.is_absolute() else case_root / configured_output
    output_dir = output_dir.resolve()
    actual_reports = tuple(name for name in expected_files if (output_dir / name).is_file())
    assert actual_reports == expected_files
    assert {path.name for path in output_dir.iterdir()} == {*expected_files, "log.txt"}
    assert (output_dir / "log.txt").is_file()
    assert "status: incomplete" in (output_dir / "log.txt").read_text(encoding="utf-8")
    manifest = json.loads(
        (output_dir / "ingot_original_report_manifest.json").read_text(encoding="utf-8"))
    assert manifest["complete"] is False
    assert tuple(manifest["computed_report_files"]) == expected_files[:-1]
    assert any(row.get("blockers") or row.get("status") in {"PARTIAL", "DEFERRED", "UNSUPPORTED"}
               for row in manifest["artifacts"])
    result = capsys.readouterr()
    assert "Original request remains incomplete" in result.out
    assert result.err == ""


def test_raw_fx_original_xml_publishes_only_computed_reports_and_manifest(tmp_path, capsys):
    ore_xml = _stage(tmp_path, "Exposure/Input/ore_fx.xml")
    _assert_partial_cli(ore_xml, (
        "npv.csv", "additional_results.csv", "curves_supported.csv", "curves_coverage.csv", "flows.csv",
        "cube.csv.gz", "scenariodata.csv.gz", "rawcube.csv", "netcube.csv",
        "exposure_nettingset_CPTY_A.csv", "exposure_trade_FXFWD_EURUSD_10Y.csv",
        "exposure_trade_FX_CALL_OPTION_EURUSD_10Y.csv",
        "exposure_trade_FX_PUT_OPTION_EURUSD_10Y.csv", "xva.csv",
        "cva_sensitivity_nettingset_CPTY_A.csv", "colva_nettingset_CPTY_A.csv",
        "todaysmarketcalibration_rates_scoped.csv",
        "todaysmarketcalibration_cashflows_rates_scoped.csv", "todaysmarketcalibration_coverage.json",
        "ingot_original_report_manifest.json",
    ), capsys)
    import csv
    output = ore_xml.parent.parent / "Output/fx"
    with (output / "npv.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3 and all("MATURING" not in row["#TradeId"] for row in rows)
    assert rows[1]["NotionalCurrency"] == "USD"
    with (output / "flows.csv").open() as stream:
        flows = list(csv.DictReader(stream))
    assert [row["FlowType"] for row in flows] == ["Notional", "Notional", "ExpectedFlow", "ExpectedFlow"]
    assert len(list(csv.DictReader((output/"additional_results.csv").open()))) == 69
    manifest = json.loads((output / "ingot_original_report_manifest.json").read_text())
    scope = next(row for row in manifest["artifacts"] if row["name"] == "simulation_scope")
    assert len(scope["factor_order"]) == 9 and len(scope["full_sobol_factor_order"]) == 12
    assert len(scope["excluded_expired_trades"]) == 2


def test_raw_fra_original_xml_publishes_ordered_npv_cashflow_and_manifest(tmp_path, capsys):
    ore_xml = _stage(tmp_path, "Exposure/Input/ore_fra.xml")
    _assert_partial_cli(ore_xml, (
        "npv.csv", "flows.csv", "curves_supported.csv", "curves_coverage.csv", "cube.csv.gz", "scenariodata.csv.gz", "rawcube.csv", "netcube.csv",
        "exposure_nettingset_CPTY_A.csv", "exposure_trade_averageOIS.csv",
        "exposure_trade_averageOIS1.csv", "exposure_trade_averageOIS2.csv",
        "exposure_trade_fra1.csv", "xva.csv",
        "cva_sensitivity_nettingset_CPTY_A.csv", "colva_nettingset_CPTY_A.csv",
        "todaysmarketcalibration_rates_scoped.csv",
        "todaysmarketcalibration_cashflows_rates_scoped.csv", "todaysmarketcalibration_coverage.json",
        "ingot_original_report_manifest.json",
    ), capsys)
    import csv
    output = ore_xml.parent.parent / "Output/fra"
    with (output / "xva.csv").open() as stream:
        net = next(csv.DictReader(stream))
    assert float(net["CVA"]) == pytest.approx(69358.25, abs=0.01)
    assert float(net["DVA"]) == pytest.approx(167799.42, abs=0.01)
    assert float(net["FBA"]) == pytest.approx(81687.52, abs=0.01)
    assert float(net["FCA"]) == pytest.approx(-11196.78, abs=0.01)
    with (output / "flows.csv").open() as stream:
        first = next(csv.DictReader(stream))
    assert first["FlowType"] == "InterestProjected"
    assert first["fixingDate"] == "2016-05-04"


def test_raw_capfloor_original_xml_publishes_ordered_reports_and_manifest(tmp_path, capsys):
    ore_xml = _stage(tmp_path, "Exposure/Input/ore_capfloor.xml")
    _assert_partial_cli(ore_xml, (
        "npv.csv", "additional_results.csv", "flows.csv", "curves_supported.csv", "curves_coverage.csv",
        "cube.csv.gz", "scenariodata.csv.gz", "rawcube.csv", "netcube.csv",
        "exposure_nettingset_CPTY_A.csv", "exposure_trade_collar_02.csv",
        "exposure_nettingset_CPTY_B.csv", "exposure_trade_cap_01.csv",
        "exposure_trade_floor_01.csv", "xva.csv",
        "cva_sensitivity_nettingset_CPTY_A.csv", "colva_nettingset_CPTY_A.csv",
        "cva_sensitivity_nettingset_CPTY_B.csv", "colva_nettingset_CPTY_B.csv",
        "todaysmarketcalibration_rates_scoped.csv",
        "todaysmarketcalibration_cashflows_rates_scoped.csv", "todaysmarketcalibration_coverage.json",
        "ingot_original_report_manifest.json",
    ), capsys)


def test_raw_market_risk_publishes_sensitivity_and_scope_coverage(tmp_path, capsys):
    ore_xml = _stage(tmp_path, "MarketRisk/Input/ore_sensi.xml")
    _assert_partial_cli(ore_xml, (
        "sensitivity.csv", "parsensitivity.csv", "scenario.csv", "sensitivity_config.csv",
        "scenario_par_rates.csv", "jacobi.csv", "jacobi_inverse.csv",
        "sensitivity_coverage.csv", "sensitivity_scope.json", "ingot_original_report_manifest.json",
    ), capsys)
    manifest = json.loads(
        (ore_xml.parent.parent / "Output/Sensi/ingot_original_report_manifest.json")
        .read_text(encoding="utf-8"))
    assert manifest["capability"] == "market_risk_sensitivity"
    assert "sensitivity" in manifest["requested_analytics"]


def test_capability_selection_uses_active_analytics_and_product_types(tmp_path):
    ore_xml = _stage(tmp_path, "Exposure/Input/ore_fx.xml")
    assert select_original_cli_capability(ore_xml) == "exposure_linear_lgm_original"

    root = ET.parse(ore_xml).getroot()
    root.find("./Analytics/Analytic[@type='npv']/Parameter[@name='outputFileName']").text = "price-renamed.csv"
    root.find("./Setup/Parameter[@name='outputPath']").text = "PublishedElsewhere"
    ET.ElementTree(root).write(ore_xml, encoding="utf-8", xml_declaration=True)
    assert select_original_cli_capability(ore_xml) == "exposure_linear_lgm_original"


def test_generic_swap_request_does_not_select_original_product_route():
    ore_xml = Path(__file__).resolve().parents[1] / "fixtures/minimal_eur_swap/Input/ore.xml"
    assert select_original_cli_capability(ore_xml) is None


def test_cli_marks_a_complete_prepared_bundle_complete(tmp_path, monkeypatch, capsys):
    ore_xml = tmp_path / "ore.xml"
    ore_xml.write_text(
        "<ORE><Setup><Parameter name='outputPath'>Published</Parameter></Setup></ORE>",
        encoding="utf-8",
    )
    bundle = OriginalCliReportBundle(
        "test_capability", ore_xml.resolve(), "0" * 64, ("npv",),
        {"price.csv": "NPV\n1\n"}, True, "one prepared analytic",
    )
    monkeypatch.setattr(
        cli_module, "dispatch_ore_capability",
        lambda *_args, **_kwargs: EngineCapabilityDispatch(
            "original_cli_reports", EngineCapabilityStatus.RESOLVED,
            prepared_result=bundle),
    )

    assert main([str(ore_xml)]) == 0
    output_dir = tmp_path / "Published"
    assert {path.name for path in output_dir.iterdir()} == {
        "price.csv", "log.txt", "ingot_original_report_manifest.json"}
    receipt = json.loads((output_dir / "ingot_original_report_manifest.json").read_text())
    assert receipt["complete"] is True
    assert receipt["computed_report_files"] == ["price.csv"]
    log = (output_dir / "log.txt").read_text(encoding="utf-8")
    assert "status: complete" in log
    assert "planned reports: price.csv" in log
    assert capsys.readouterr().err == ""


def test_cli_same_output_path_complete_partial_complete(tmp_path, monkeypatch, capsys):
    source = tmp_path / "ore.xml"
    source.write_text(
        "<ORE><Setup><Parameter name='outputPath'>Published</Parameter></Setup></ORE>",
        encoding="utf-8",
    )
    output = tmp_path / "Published"
    output.mkdir()
    (output / "keep.txt").write_text("not owned by INGOT")
    receipt_name = "ingot_original_report_manifest.json"

    def dispatch(reports, complete, error=None):
        prepared = OriginalCliReportBundle(
            "test_capability", source.resolve(), "a" * 64, ("npv", "xva"),
            reports, complete, "test report generation", error=error)
        monkeypatch.setattr(
            cli_module, "dispatch_ore_capability",
            lambda *_args, **_kwargs: EngineCapabilityDispatch(
                "original_cli_reports", EngineCapabilityStatus.RESOLVED,
                prepared_result=prepared),
        )

    dispatch({"npv.csv": "NPV\n1\n", "xva.csv": "CVA\n1\n"}, True)
    assert main([str(source)]) == 0
    first = json.loads((output / receipt_name).read_text())
    assert first["complete"] is True
    assert (output / "xva.csv").exists()

    dispatch({"npv.csv": "NPV\n2\n"}, False, "XVA unsupported")
    assert main([str(source)]) == 255
    second = json.loads((output / receipt_name).read_text())
    assert second["complete"] is False
    assert second["generation_id"] != first["generation_id"]
    assert second["computed_report_files"] == ["npv.csv"]
    assert not (output / "xva.csv").exists()
    assert "status: incomplete" in (output / "log.txt").read_text()

    dispatch({"npv.csv": "NPV\n3\n", "xva.csv": "CVA\n3\n"}, True)
    assert main([str(source)]) == 0
    third = json.loads((output / receipt_name).read_text())
    assert third["complete"] is True
    assert third["generation_id"] != second["generation_id"]
    assert third["computed_report_files"] == ["npv.csv", "xva.csv"]
    assert third["error"] is None
    assert (output / "xva.csv").read_text() == "CVA\n3\n"
    assert (output / "keep.txt").read_text() == "not owned by INGOT"
    assert "status: complete" in (output / "log.txt").read_text()
    assert capsys.readouterr().err == ""
