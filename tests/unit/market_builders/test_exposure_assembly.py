"""Unchanged original Exposure market stage, independent of analytics."""

from tests.fixtures.test_source_roots import NATIVE_ROOT
from pathlib import Path
from shutil import copy2
from dataclasses import replace
from xml.etree import ElementTree as ET
from types import SimpleNamespace

import pytest
import QuantLib as ql

from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.ore_exposure_errors import ExposureMarketAssemblyError


INPUT = NATIVE_ROOT / 'Examples/Exposure/Input'


def test_mixed_overnight_capfloor_does_not_select_legacy_usd_term_diagnostic(tmp_path):
    from ingot.adapters.ore_exposure_market import _supports_legacy_usd_cubic_diagnostic

    config = tmp_path / "curveconfig.xml"
    config.write_text("""<CurveConfiguration><CapFloorVolatilities>
      <CapFloorVolatility><CurveId>GBP_ON</CurveId><VolatilityType>Normal</VolatilityType>
      <InputType>OptionletVolatilities</InputType><Index>GBP-SONIA</Index></CapFloorVolatility>
      <CapFloorVolatility><CurveId>USD_CF_N</CurveId><VolatilityType>Normal</VolatilityType>
      <IborIndex>USD-LIBOR-3M</IborIndex></CapFloorVolatility>
      </CapFloorVolatilities></CurveConfiguration>""")
    roles = {"pricing": SimpleNamespace(objects={"CapFloorVolatilities": SimpleNamespace(
        values={"GBP": "CapFloorVolatility/GBP/GBP_ON"})})}
    requirements = SimpleNamespace(kinds=frozenset({"CapFloor", "Swap"}),
                                    currencies=frozenset({"GBP", "EUR"}),
                                    indexes=frozenset({"GBP-SONIA"}))
    assert not _supports_legacy_usd_cubic_diagnostic(requirements, roles, config)


@pytest.mark.skipif(not (INPUT / "ore_fx.xml").is_file(), reason="pinned ORE source unavailable")
def test_fx_pricing_and_calibration_use_distinct_usd_curves():
    result = assemble_exposure_market(INPUT / "ore_fx.xml")
    pricing = result.roles["pricing"]
    calibration = result.roles["lgmcalibration"]
    assert (calibration.selector.requested_configuration,
            calibration.selector.selected_configuration) == ("collateral_inccy", "collateral_inccy")
    for role_name in ("fxcalibration", "pricing", "simulation"):
        selector = result.roles[role_name].selector
        assert (selector.requested_configuration,
                selector.selected_configuration) == ("xois_eur", "xois_eur")
    assert pricing.selector.objects["DiscountingCurves"].values["USD"] == "Yield/USD/USD-IN-EUR"
    assert calibration.selector.objects["DiscountingCurves"].values["USD"] == "Yield/USD/USD1D"
    assert pricing.discount_curves["USD"] is not calibration.discount_curves["USD"]
    assert result.available_curves["Yield/USD/USD-IN-EUR"] is pricing.discount_curves["USD"]
    assert result.available_curves["Yield/USD/USD1D"] is calibration.discount_curves["USD"]
    assert result.available_curves["Yield/EUR/EUR1D"] is result.roles["simulation"].discount_curves["EUR"]
    assert result.available_curves["Yield/EUR/EUR1D"] is not result.available_curves["Yield/EUR/EUR3M"]
    assert pricing.discount_curves["EUR"] is calibration.discount_curves["EUR"]
    assert pricing.fx_spots["EURUSD"] == pytest.approx(result.roles["simulation"].fx_spots["EURUSD"])
    assert pricing.local_to_eur("USD") * pricing.fx_spots["EURUSD"] == pytest.approx(1.0, abs=1e-15)
    assert pricing.missing == ()
    assert pricing.fx_volatilities["EURUSD"] is result.available_fx_volatilities[
        "FXVolatility/EUR/USD/EURUSD"]
    assert not calibration.missing
    assert len(result.source_sha256["marketDataFile"]) == 64
    assert len(result.curve_quote_key_sha256["USD-IN-EUR"]) == 64
    assert "curves: requested todays-market calibration report is unavailable" in result.curve_report_blockers
    assert "Yield/CHF/CHF-IN-EUR" in result.available_curves


@pytest.mark.skipif(not (INPUT / "ore_fra.xml").is_file(), reason="pinned ORE source unavailable")
def test_fra_binds_source_built_eur6m_projection():
    result = assemble_exposure_market(INPUT / "ore_fra.xml")
    assert result.source_files["simulationFile"] == result.simulation_source.path
    assert result.simulation_source.path == (INPUT / "simulation.xml").resolve()
    assert result.simulation_source.factor_order == (
        "IR:EUR", "IR:USD", "IR:GBP", "IR:CHF", "IR:JPY",
        "FX:USDEUR", "FX:GBPEUR", "FX:CHFEUR", "FX:JPYEUR",
    )
    assert any(item.startswith("EQ:") for item in result.simulation_source.unsupported_factor_families)
    assert any(item.startswith("COM:") for item in result.simulation_source.unsupported_factor_families)
    assert any(item.startswith("IR:") for item in result.simulation_source.active_calibrations)
    assert any(item.startswith("FX:") for item in result.simulation_source.active_calibrations)
    assert any("CPTY_A" in item for item in result.simulation_source.unresolved_correlations)
    with pytest.raises(ValueError, match="unsupported factors|active calibration|unresolved correlations"):
        result.simulation_source.require_supported_rates_fx_path_model()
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
    assert pricing.local_to_eur("USD") == pytest.approx(1.0 / pricing.fx_spots["EURUSD"])
    assert pricing.fx_volatilities["EURUSD"] is calibration.fx_volatilities["EURUSD"]
    assert len(pricing.fx_volatilities["EURUSD"].pillars) == 7
    with pytest.raises(ExposureMarketAssemblyError, match="source FX conversion USD/EUR is unavailable"):
        replace(pricing, fx_spots={}).local_to_eur("USD")
    diagnostic = result.cubic_optionlet_diagnostic
    assert diagnostic is not None
    assert diagnostic.source == "pinned_raw_QuantExt_Cubic_Cubic_mathematical_diagnostic"
    assert len(diagnostic.fixing_dates) == 79
    assert diagnostic.max_abs_unit_pv_residual < 1e-12
    assert result.available_fx_spots["FX/EUR/USD"] == pytest.approx(
        pricing.fx_spots["EURUSD"])
    changed_spots = dict(result.available_fx_spots)
    changed_spots["FX/EUR/USD"] *= 2
    with pytest.raises(ValueError, match="not its selected shared source object"):
        replace(result, available_fx_spots=changed_spots)


@pytest.mark.skipif(not (INPUT / "ore_fx.xml").is_file(), reason="pinned ORE source unavailable")
def test_valid_changed_pricing_selector_resolves_actual_roles(tmp_path):
    source = INPUT / "ore_fx.xml"
    root = ET.parse(source).getroot()
    for node in root.findall("./Setup/Parameter"):
        if node.get("name") == "inputPath":
            node.text = str(source.parent.resolve())
        if node.get("name") in {"curveConfigFile", "conventionsFile", "marketDataFile", "marketConfigFile", "portfolioFile"}:
            node.text = str((source.parent / node.text).resolve())
    root.find("./Markets/Parameter[@name='pricing']").text = "collateral_inccy"
    altered = tmp_path / "ore_fx.xml"
    ET.ElementTree(root).write(altered)
    result = assemble_exposure_market(altered)
    assert result.roles["pricing"].selector.requested_configuration == "collateral_inccy"
    assert result.roles["pricing"].discount_curves["USD"] is result.available_curves[
        result.roles["pricing"].selector.objects["DiscountingCurves"].values["USD"]]


@pytest.mark.skipif(not (INPUT / "ore_fx.xml").is_file(), reason="pinned ORE source unavailable")
def test_changed_engine_source_is_retained_and_checked_after_assembly(tmp_path):
    exposure_input = tmp_path / "Examples/Exposure/Input"
    shared_input = tmp_path / "Examples/Input"
    exposure_input.mkdir(parents=True)
    shared_input.mkdir(parents=True)
    copy2(INPUT / "ore_fx.xml", exposure_input / "ore_fx.xml")
    copy2(INPUT / "portfolio_fx.xml", exposure_input / "portfolio_fx.xml")
    for name in ("curveconfig.xml", "conventions.xml", "market_20160205.txt", "calendaradjustment.xml",
                 "todaysmarket.xml", "fixings_20160205.txt", "pricingengine.xml", "currencies.xml"):
        copy2((INPUT / "../../Input" / name).resolve(), shared_input / name)
    copy2(INPUT / "simulation.xml", exposure_input / "simulation.xml")
    engine = shared_input / "pricingengine.xml"
    engine.write_bytes(engine.read_bytes() + b"\n<!-- changed -->\n")
    result = assemble_exposure_market(exposure_input / "ore_fx.xml")
    from hashlib import sha256
    assert result.source_sha256["pricingEnginesFile"] == sha256(engine.read_bytes()).hexdigest()
    engine.write_bytes(engine.read_bytes() + b"\n<!-- changed after binding -->")
    with pytest.raises(ExposureMarketAssemblyError, match="source changed: pricingEnginesFile"):
        result.assert_sources_unchanged()


@pytest.mark.skipif(not (INPUT / "ore_ccs.xml").is_file(), reason="pinned ORE source unavailable")
def test_ccs_binds_configured_usd6m_projection_and_dependencies():
    result = assemble_exposure_market(INPUT / "ore_ccs.xml")
    pricing = result.roles["pricing"]
    assert pricing.fx_spots["EURUSD"] > 0
    assert pricing.index_curves["EUR-EURIBOR-3M"] is not None
    assert pricing.index_curves["EUR-EURIBOR-6M"] is not None
    assert pricing.missing == ()
    assert pricing.selector.objects["IndexForwardingCurves"].values[
        "USD-LIBOR-6M"] == "Yield/USD/USD6M"
    assert pricing.index_curves["USD-LIBOR-6M"] is result.available_curves["Yield/USD/USD6M"]
    assert "Yield/USD/USD6M" in result.curve_quote_evidence
    assert result.curve_quote_key_sha256["USD6M"] == result.curve_quote_evidence[
        "Yield/USD/USD6M"][0]
    assert pricing.discount_curves["USD"] is result.available_curves["Yield/USD/USD-IN-EUR"]
    assert pricing.discount_curves["USD"] is not result.available_curves["Yield/USD/USD1D"]
    stale_quote_keys = dict(result.curve_quote_key_sha256)
    stale_quote_keys["USD6M"] = "0" * 64
    with pytest.raises(ValueError, match="selected curve quote evidence differs from assembly provenance"):
        replace(result, curve_quote_key_sha256=stale_quote_keys)


@pytest.mark.skipif(not (NATIVE_ROOT / "Examples/ExposureWithCollateral/Input/ore.xml").is_file(),
                    reason="staged historical ExposureWithCollateral source unavailable")
def test_historical_exposure_entrypoint_builds_source_selected_helpers():
    entry = NATIVE_ROOT / "Examples/ExposureWithCollateral/Input/ore.xml"
    result = assemble_exposure_market(entry)
    assert result.asof.isoformat() == "2016-02-05"
    for reference in ("Yield/EUR/EUR6M", "Yield/USD/USD6M"):
        assert reference in result.available_curves
        assert any(column[2] == reference for column in result.curve_columns)
        digest, residual = result.curve_quote_evidence[reference]
        assert len(digest) == 64
        assert 0 <= residual <= 1e-8


@pytest.mark.skipif(not (INPUT / "ore_swaption.xml").is_file(), reason="pinned ORE source unavailable")
def test_swaption_and_callable_swap_require_vol_and_model():
    result = assemble_exposure_market(INPUT / "ore_swaption.xml")
    pricing = result.roles["pricing"]
    assert "pricing:SwaptionVolatilities:EUR:SwaptionVolatility/EUR/EUR_SW_N" in pricing.missing
    assert "pricing:Swaption/CallableSwap model and exercise engine:unavailable" in pricing.missing
