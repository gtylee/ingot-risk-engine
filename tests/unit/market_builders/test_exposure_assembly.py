"""Unchanged original Exposure market stage, independent of analytics."""
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest
import QuantLib as ql

from ingot.market_builders.exposure_assembly import assemble_exposure_market


INPUT = Path("/Users/gordonlee/Documents/Engine/Examples/Exposure/Input")


@pytest.mark.skipif(not (INPUT / "ore_fx.xml").is_file(), reason="pinned ORE source unavailable")
def test_fx_pricing_and_calibration_use_distinct_usd_curves():
    result = assemble_exposure_market(INPUT / "ore_fx.xml")
    pricing = result.roles["pricing"]
    calibration = result.roles["lgmcalibration"]
    assert pricing.selector.objects["DiscountingCurves"].values["USD"] == "Yield/USD/USD-IN-EUR"
    assert calibration.selector.objects["DiscountingCurves"].values["USD"] == "Yield/USD/USD1D"
    assert pricing.discount_curves["USD"] is not calibration.discount_curves["USD"]
    assert pricing.discount_curves["EUR"] is calibration.discount_curves["EUR"]
    assert pricing.fx_spots["EURUSD"] == pytest.approx(result.roles["simulation"].fx_spots["EURUSD"])
    assert pricing.missing == ("pricing:FxVolatilities:EURUSD:FXVolatility/EUR/USD/EURUSD",)
    assert not calibration.missing
    assert len(result.source_sha256["marketDataFile"]) == 64
    assert len(result.curve_quote_key_sha256["USD-IN-EUR"]) == 64
    assert "curves: requested todays-market calibration report is unavailable" in result.curve_report_blockers
    assert any("unbuilt discount object CHF" in issue for issue in result.curve_report_blockers)


@pytest.mark.skipif(not (INPUT / "ore_fra.xml").is_file(), reason="pinned ORE source unavailable")
def test_fra_binds_source_built_eur6m_projection():
    result = assemble_exposure_market(INPUT / "ore_fra.xml")
    for role in ("pricing", "lgmcalibration", "simulation"):
        bound = result.roles[role]
        assert set(bound.discount_curves) == {"EUR", "USD"}
        assert set(bound.index_curves) == {"USD-FedFunds", "EUR-EURIBOR-6M"}
        assert bound.index_curves["USD-FedFunds"] is result.roles["lgmcalibration"].discount_curves["USD"]
        assert not bound.missing
    assert len(result.curve_quote_key_sha256["EUR6M"]) == 64
    projection = result.roles["pricing"].index_curves["EUR-EURIBOR-6M"]
    assert projection.discount(ql.Date(1, 3, 2036)) > 0
    assert result.curve_report_blockers
    assert any("unsupported credit object" in issue for issue in result.curve_report_blockers)


@pytest.mark.skipif(not (INPUT / "ore_capfloor.xml").is_file(), reason="pinned ORE source unavailable")
def test_capfloor_binds_usd_index_and_reports_vol_dependency():
    result = assemble_exposure_market(INPUT / "ore_capfloor.xml")
    pricing = result.roles["pricing"]
    calibration = result.roles["lgmcalibration"]
    assert pricing.index_curves["USD-LIBOR-3M"] is calibration.index_curves["USD-LIBOR-3M"]
    assert pricing.discount_curves["USD"] is not calibration.discount_curves["USD"]
    assert pricing.missing == ("pricing:CapFloorVolatilities:USD:CapFloorVolatility/USD/USD_CF_N",)


@pytest.mark.skipif(not (INPUT / "ore_fx.xml").is_file(), reason="pinned ORE source unavailable")
def test_changed_pricing_selector_rebinds_actual_curve_without_role_leak(tmp_path):
    source = INPUT / "ore_fx.xml"
    root = ET.parse(source).getroot()
    for node in root.findall("./Setup/Parameter"):
        if node.get("name") in {"curveConfigFile", "conventionsFile", "marketDataFile", "marketConfigFile", "portfolioFile"}:
            node.text = str((source.parent / node.text).resolve())
    root.find("./Markets/Parameter[@name='pricing']").text = "collateral_inccy"
    altered = tmp_path / "ore_fx.xml"
    ET.ElementTree(root).write(altered)
    result = assemble_exposure_market(altered)
    assert result.roles["pricing"].discount_curves["USD"] is result.roles["lgmcalibration"].discount_curves["USD"]
    assert result.roles["pricing"].selector.objects["DiscountingCurves"].values["USD"] == "Yield/USD/USD1D"
