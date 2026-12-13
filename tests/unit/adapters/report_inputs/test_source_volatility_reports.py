"""Scoped volatility companion source identity, grids, and no-oracle gates."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.report_inputs.source_volatility_reports import (
    VOL_CALIBRATION_COVERAGE_FILENAME, build_source_volatility_reports,
)
from ingot.adapters.report_inputs.source_volatility_selection import selected_volatility_config
from ingot.reports.market_calibration_volatility import (
    SCOPED_VOL_CALIBRATION_FILENAME, FxAtmVolatilityCalibration,
    IrVolatilityCalibration, render_volatility_calibration,
)


def test_joint_calendar_render_and_distinct_rate_and_fx_id_formats():
    fx = FxAtmVolatilityCalibration(
        "FXVolatility/USD/CAD/USDCAD_ATM", "Actual/365 (Fixed)", "JoinHolidays(US settlement, Canada)")
    cap = IrVolatilityCalibration("CapFloorVolatility/CAD/CAD_CF", "Actual/365 (Fixed)",
                                 "Canada", "Normal", "3M")
    swaption = IrVolatilityCalibration(
        "SwaptionVolatility/CAD/CAD_SW", "Actual/365 (Fixed)", "Canada", "ShiftedLognormal")
    rendered = list(csv.reader(render_volatility_calibration((swaption, cap), (fx,)).splitlines()))
    assert [row[0] for row in rendered[1:]] == ["fxVol"] * 10 + ["irVol"] * 9
    assert rendered[2] == ["fxVol", "USDCAD_ATM", "calendar", "", "", "", "string",
                           "JoinHolidays(US settlement, Canada)"]
    assert rendered[10] == ["fxVol", "USDCAD_ATM", "isArbitrageFree", "", "", "", "bool", "true"]
    assert rendered[15] == ["irVol", cap.reference, "tenor", "0", "", "", "string", "3M"]
    assert rendered[19] == ["irVol", swaption.reference, "volatilityType", "", "", "", "string",
                            "ShiftedLognormal"]
    with pytest.raises(ValueError, match="duplicated"):
        render_volatility_calibration(
            (), (fx, FxAtmVolatilityCalibration("FXVolatility/EUR/USD/USDCAD_ATM", "DC", "Cal")))


def test_effective_local_report_config_overrides_global_per_field():
    config = ET.fromstring("""
        <CurveConfiguration>
          <ReportConfiguration><FXVolatilities><Report>
            <ReportOnMoneynessGrid>true</ReportOnMoneynessGrid>
          </Report></FXVolatilities></ReportConfiguration>
          <FXVolatilities>
            <FXVolatility><CurveId>USDCAD</CurveId><Report>
                <ReportOnMoneynessGrid>false</ReportOnMoneynessGrid>
            </Report></FXVolatility>
            <FXVolatility><CurveId>USDJPY</CurveId></FXVolatility>
          </FXVolatilities>
        </CurveConfiguration>
    """)
    row = selected_volatility_config(config, "FxVolatilities", "FXVolatility/USD/CAD/USDCAD")
    assert row.findtext("CurveId") == "USDCAD"
    with pytest.raises(ValueError, match="nonempty.*ReportOnMoneynessGrid"):
        selected_volatility_config(config, "FxVolatilities", "FXVolatility/USD/JPY/USDJPY")
    ET.SubElement(config.find("./ReportConfiguration/FXVolatilities/Report"), "Expiries").text = "3Y"
    with pytest.raises(ValueError, match="nonempty.*Expiries"):
        selected_volatility_config(config, "FxVolatilities", "FXVolatility/USD/CAD/USDCAD")


def test_source_identity_drift_preserves_only_scoped_blocker(tmp_path):
    entrypoint = tmp_path / "ore.xml"
    entrypoint.write_text("<ORE/>")
    result = build_source_volatility_reports(entrypoint, expected_source={"oreXml": "0" * 64})
    assert result.row_count == 0
    assert set(result.files) == {VOL_CALIBRATION_COVERAGE_FILENAME}
    assert "changed" in " ".join(result.blockers)


@pytest.mark.parametrize(("arm", "omit"), [
    ("original", None), ("fx-quote", None), ("fx-role-sim", None),
    ("fx-role-sim-fallback", None), ("fx-default-alt", None), ("fx-no-links", None),
    ("fx-dormant", None), ("fx-role", None), ("cap-consumer-off", None),
    ("fx-one-link", b"fxVol,EURUSD,"),
    ("ir-tenor", b"irVol,SwaptionVolatility/EUR/EUR_SW_N,"),
    ("fx-expiry", None),
])
def test_independent_native_frozen_scope_is_exact(tmp_path, arm, omit):
    frozen = os.environ.get("INGOT_VOL_CALIBRATION_ORACLE_BASE")
    if not frozen:
        pytest.skip("set INGOT_VOL_CALIBRATION_ORACLE_BASE to the independently frozen raw-only cases")
    source = Path(frozen) / arm
    raw = tmp_path / "Examples"
    shutil.copytree(source / "Examples/Input", raw / "Input")
    shutil.copytree(source / "Examples/Exposure/Input", raw / "Exposure/Input")
    result = build_source_volatility_reports(raw / "Exposure/Input/ore_mixed.xml")
    assert not (raw / "Exposure/Output").exists()
    expected = (source / "vols.native.csv").read_bytes()
    if omit:
        expected = b"".join(line for line in expected.splitlines(keepends=True) if not line.startswith(omit))
    assert result.files[SCOPED_VOL_CALIBRATION_FILENAME].encode() == expected
    coverage = json.loads(result.files[VOL_CALIBRATION_COVERAGE_FILENAME])
    assert coverage["full_market_calibration_complete"] is False
    assert coverage["volatility_cashflow_rows"] == 0
    assert sum(coverage["rows_by_family"].values()) == result.row_count
    blocked = {item["reference"]: item for item in coverage["objects"] if item["status"] == "UNSUPPORTED"}
    absent = {item["reference"] for item in coverage["objects"] if item["status"] == "NATIVE_NOT_REPORTED"}
    fx = "FXVolatility/EUR/USD/EURUSD"
    if arm == "fx-no-links":
        assert fx in absent and fx not in blocked
    if arm == "fx-one-link":
        assert "one-sided" in blocked[fx]["reason"] and fx not in absent
    if arm == "fx-expiry":
        assert "effective volatility report" in blocked[fx]["reason"] and fx not in absent
    if arm == "ir-tenor":
        assert "effective volatility report" in blocked["SwaptionVolatility/EUR/EUR_SW_N"]["reason"]
    if arm == "fx-role-sim":
        consumers = {item["reference"]: item["consumers"] for item in coverage["objects"]}
        alternate = consumers["FXVolatility/EUR/USD/EURUSD_DIAG_ALT"]
        assert len(alternate) == 1 and alternate[0]["role"] == "simulation"
        assert {d["role"] for d in consumers[fx]} == {"fxcalibration"}


def test_simulation_demand_uses_role_overlay_without_enumerating_dormant_sources(tmp_path):
    from ingot.adapters.ore_market_selection import resolve_market_roles
    from ingot.adapters.report_inputs.source_volatility_selection import select_simulation_volatilities

    configs = tmp_path / "todaysmarket.xml"
    configs.write_text("""
      <TodaysMarket>
        <Configuration id="selected"><FxVolatilitiesId>custom</FxVolatilitiesId></Configuration>
        <FxVolatilities id="default">
          <FxVolatility pair="CADUSD">FXVolatility/CAD/USD/CADUSD</FxVolatility>
          <FxVolatility pair="CADEUR">FXVolatility/CAD/EUR/DORMANT</FxVolatility>
        </FxVolatilities>
        <FxVolatilities id="custom">
          <FxVolatility pair="CADJPY">FXVolatility/CAD/JPY/JPYALT</FxVolatility>
        </FxVolatilities>
        <CapFloorVolatilities id="default">
          <CapFloorVolatility currency="CAD">CapFloorVolatility/CAD/CADCF</CapFloorVolatility>
        </CapFloorVolatilities>
      </TodaysMarket>
    """)
    roles = resolve_market_roles(ET.fromstring("""
      <ORE><Markets><Parameter name="pricing">default</Parameter>
        <Parameter name="simulation">selected</Parameter></Markets></ORE>
    """), configs)
    market = ET.fromstring("""
      <Market>
        <FxVolatilities><Simulate>false</Simulate><CurrencyPairs>
          <CurrencyPair>USDCAD</CurrencyPair><CurrencyPair>JPYCAD</CurrencyPair>
        </CurrencyPairs></FxVolatilities>
        <CapFloorVolatilities><Simulate>false</Simulate>
          <Currencies><Currency>CAD</Currency></Currencies></CapFloorVolatilities>
      </Market>
    """)
    demand, blockers = select_simulation_volatilities(market, roles["simulation"])
    assert not blockers
    assert {row.consumer: (row.selection.object_reference, row.selection.source_section_id)
            for row in demand} == {
        "simulation:CAD": ("CapFloorVolatility/CAD/CADCF", "default"),
        "simulation:USDCAD": ("FXVolatility/CAD/USD/CADUSD", "default"),
        "simulation:JPYCAD": ("FXVolatility/CAD/JPY/JPYALT", "custom"),
    }


def test_live_models_reused_without_market_or_model_surface_rebuild(monkeypatch):
    from dataclasses import replace

    from ingot.adapters.market_inputs.exposure_ccs_calibration_market import (
        build_exposure_ccs_calibration_market,
    )
    from ingot.adapters.ore_exposure_market import assemble_exposure_market
    from ingot.adapters.report_inputs import source_volatility_build, source_volatility_reports

    frozen = os.environ.get("INGOT_VOL_CALIBRATION_ORACLE_BASE")
    if not frozen:
        pytest.skip("set INGOT_VOL_CALIBRATION_ORACLE_BASE to the independent frozen source")
    fixture = Path(frozen)
    # The production builder never reads any oracle file from this root.
    entrypoint = fixture / "original/Examples/Exposure/Input/ore_mixed.xml"
    assembly = assemble_exposure_market(
        entrypoint, include_simulation_index_curves=True, include_ccs_calibration_market=False)
    paths = assembly.source_files
    calibrated = build_exposure_ccs_calibration_market(
        simulation_file=paths["simulationFile"], curve_config_file=paths["curveConfigFile"],
        conventions_file=paths["conventionsFile"], market_config_file=paths["marketConfigFile"],
        market_data_file=paths["marketDataFile"], fixing_data_file=paths["fixingDataFile"],
        asof=assembly.asof, market_roles={key: item.selector for key, item in assembly.roles.items()},
        existing_curves=assembly.available_curves, existing_curve_evidence=assembly.curve_quote_evidence,
        rates_fx_marginal=True,
    )
    selected = replace(assembly, ccs_calibration_market=calibrated)

    def fail_on_rebuild(*args, **kwargs):
        pytest.fail("the report rebuilt an already source-bound market or model surface")

    monkeypatch.setattr(source_volatility_reports, "assemble_exposure_market", fail_on_rebuild)
    monkeypatch.setattr(source_volatility_build, "_swaption_surface", fail_on_rebuild)
    monkeypatch.setattr(source_volatility_build, "_fx_surface", fail_on_rebuild)
    result = build_source_volatility_reports(entrypoint, assembly=selected)
    assert not result.blockers
    assert result.files[SCOPED_VOL_CALIBRATION_FILENAME].encode() == (
        fixture / "original/vols.native.csv").read_bytes()
