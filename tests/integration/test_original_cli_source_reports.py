"""Full original CLI publication from unchanged pinned raw inputs; opt-in integration."""
from __future__ import annotations

from tests.fixtures.test_source_roots import PYTHONORE_ROOT

import json
import os
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

import pytest

from ingot.cli import main


pytestmark = pytest.mark.skipif(os.environ.get("INGOT_ORIGINAL_CLI_SOURCE") != "1",
    reason="full original raw CLI source publication is an opt-in integration gate")

EXAMPLES = Path(os.environ.get("INGOT_ORIGINAL_CLI_EXAMPLES", str(PYTHONORE_ROOT / 'Examples')))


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
    exit_code = main([str(ore_xml)])
    case_root = ore_xml.parent.parent
    root = ET.parse(ore_xml).getroot()
    configured_output = Path(root.findtext("./Setup/Parameter[@name='outputPath']", "Output"))
    output_dir = configured_output if configured_output.is_absolute() else case_root / configured_output
    output_dir = output_dir.resolve()
    actual_reports = tuple(name for name in expected_files if (output_dir / name).is_file())
    assert actual_reports == expected_files
    assert {path.name for path in output_dir.iterdir()} == {*expected_files, "log.txt"}
    assert (output_dir / "log.txt").is_file()
    manifest = json.loads(
        (output_dir / "ingot_original_report_manifest.json").read_text(encoding="utf-8"))
    assert manifest["complete"] is False
    assert exit_code == (0 if manifest["core_analytics_complete"] else 255)
    log = (output_dir / "log.txt").read_text(encoding="utf-8")
    expected_status = "partial" if manifest["core_analytics_complete"] else "incomplete"
    assert f"status: {expected_status}" in log
    assert tuple(manifest["computed_report_files"]) == expected_files[:-1]
    assert any(row.get("blockers") or row.get("status") in {"PARTIAL", "DEFERRED", "UNSUPPORTED"}
               for row in manifest["artifacts"])
    result = capsys.readouterr()
    if manifest["core_analytics_complete"]:
        assert "supplemental reports incomplete" in result.out
    else:
        assert "Original request remains incomplete" in result.out
    assert result.err == ""


def test_raw_fx_original_xml_publishes_only_computed_reports_and_manifest(tmp_path, capfd):
    ore_xml = _stage(tmp_path, "Exposure/Input/ore_fx.xml")
    _assert_partial_cli(ore_xml, (
        "npv.csv", "additional_results.csv", "curves.csv", "flows.csv",
        "cube.csv.gz", "scenariodata.csv.gz", "rawcube.csv", "netcube.csv",
        "exposure_nettingset_CPTY_A.csv", "exposure_trade_FXFWD_EURUSD_10Y.csv",
        "exposure_trade_FX_CALL_OPTION_EURUSD_10Y.csv",
        "exposure_trade_FX_PUT_OPTION_EURUSD_10Y.csv", "xva.csv",
        "cva_sensitivity_nettingset_CPTY_A.csv", "colva_nettingset_CPTY_A.csv",
        "todaysmarketcalibration_rates_scoped.csv",
        "todaysmarketcalibration_cashflows_rates_scoped.csv", "todaysmarketcalibration_coverage.json",
        "todaysmarketcalibration_volatility_coverage.json",
        "marketdata.csv", "fixings.csv", "dividends.csv", "ingot_original_report_manifest.json",
    ), capfd)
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
    incomplete = [row for row in manifest["artifacts"]
                  if row.get("requested") and row.get("status") not in
                  {"COMPLETE", "COMPUTED", "VERIFIED"}]
    assert incomplete
    log = (output / "log.txt").read_text()
    for row in incomplete:
        assert row["name"] in log
    assert "market_calibration" in log
    assert "todaysmarketcalibration.csv" in log
    assert "published: todaysmarketcalibration.csv" not in log


def test_raw_fra_original_xml_publishes_ordered_npv_cashflow_and_manifest(tmp_path, capsys):
    ore_xml = _stage(tmp_path, "Exposure/Input/ore_fra.xml")
    _assert_partial_cli(ore_xml, (
        "npv.csv", "flows.csv", "curves.csv", "cube.csv.gz", "scenariodata.csv.gz", "rawcube.csv", "netcube.csv",
        "exposure_nettingset_CPTY_A.csv", "exposure_trade_averageOIS.csv",
        "exposure_trade_averageOIS1.csv", "exposure_trade_averageOIS2.csv",
        "exposure_trade_fra1.csv", "xva.csv",
        "cva_sensitivity_nettingset_CPTY_A.csv", "colva_nettingset_CPTY_A.csv",
        "todaysmarketcalibration_rates_scoped.csv",
        "todaysmarketcalibration_cashflows_rates_scoped.csv", "todaysmarketcalibration_coverage.json",
        "todaysmarketcalibration_volatility_scoped.csv",
        "todaysmarketcalibration_volatility_coverage.json",
        "marketdata.csv", "fixings.csv", "dividends.csv", "ingot_original_report_manifest.json",
    ), capsys)
    import csv
    output = ore_xml.parent.parent / "Output/fra"
    manifest = json.loads((output / "ingot_original_report_manifest.json").read_text())
    artifacts = {item["name"]: item for item in manifest["artifacts"]}
    assert (artifacts["curves"]["status"], artifacts["curves"]["row_count"]) == ("COMPLETE", 240)
    assert artifacts["market_calibration"]["status"] == "PARTIAL"
    with (output / "curves.csv").open() as stream:
        curves = csv.DictReader(stream)
        assert {"EUHICP", "UKRPI", "USCPI"} <= set(curves.fieldnames)
        assert len(list(curves)) == 240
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
        "npv.csv", "additional_results.csv", "flows.csv", "curves.csv",
        "cube.csv.gz", "scenariodata.csv.gz", "rawcube.csv", "netcube.csv",
        "exposure_nettingset_CPTY_A.csv", "exposure_trade_collar_02.csv",
        "exposure_nettingset_CPTY_B.csv", "exposure_trade_cap_01.csv",
        "exposure_trade_floor_01.csv", "xva.csv",
        "cva_sensitivity_nettingset_CPTY_A.csv", "colva_nettingset_CPTY_A.csv",
        "cva_sensitivity_nettingset_CPTY_B.csv", "colva_nettingset_CPTY_B.csv",
        "todaysmarketcalibration_rates_scoped.csv",
        "todaysmarketcalibration_cashflows_rates_scoped.csv", "todaysmarketcalibration_coverage.json",
        "todaysmarketcalibration_volatility_coverage.json",
        "marketdata.csv", "fixings.csv", "dividends.csv", "ingot_original_report_manifest.json",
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
