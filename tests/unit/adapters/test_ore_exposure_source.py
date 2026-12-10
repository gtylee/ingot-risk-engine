"""Source identity and scope checks for original Exposure simulation inputs."""

from tests.fixtures.test_source_roots import NATIVE_ROOT
from copy import deepcopy
import os
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.ore_exposure_source import (
    ExposureSourceError,
    inspect_exposure_simulation_source,
    resolve_exposure_source_files,
)
from ingot.adapters.report_inputs.ore_request import read_ore_report_request


FIXTURE = Path("tests/fixtures/ore_exposure_model/Exposure/Input/simulation_lgm_fixed.xml")
ORIGINAL = Path(os.environ.get("INGOT_ORE_EXAMPLES", NATIVE_ROOT / 'Examples')) / "Exposure/Input/simulation.xml"
_SETUP_FILES = (
    "curveConfigFile", "conventionsFile", "marketDataFile", "marketConfigFile",
    "portfolioFile", "fixingDataFile", "pricingEnginesFile",
)


def test_fixed_rates_fx_fixture_resolves_order_recipe_and_supported_scope():
    source = inspect_exposure_simulation_source(FIXTURE)
    assert source.factor_order == (
        "IR:EUR", "IR:USD", "IR:GBP", "IR:CHF", "IR:JPY",
        "FX:USDEUR", "FX:GBPEUR", "FX:CHFEUR", "FX:JPYEUR",
    )
    assert source.unsupported_factor_families == ()
    assert source.active_calibrations == ()
    assert source.unresolved_correlations == ()
    assert source.curve_tenors == (
        "3M", "6M", "1Y", "2Y", "3Y", "4Y", "5Y", "7Y", "10Y", "12Y", "15Y", "20Y",
    )
    assert source.curve_interpolation == "LogLinear"
    assert source.curve_extrapolation == "Y"
    source.require_supported_rates_fx_path_model()


@pytest.mark.skipif(not ORIGINAL.is_file(), reason="pinned original ORE source unavailable")
def test_original_fra_factors_and_active_unsupported_scope_are_explicit():
    source = inspect_exposure_simulation_source(ORIGINAL)
    assert source.factor_order == (
        "IR:EUR", "IR:USD", "IR:GBP", "IR:CHF", "IR:JPY",
        "FX:USDEUR", "FX:GBPEUR", "FX:CHFEUR", "FX:JPYEUR",
    )
    assert {"EQ:SP5,Lufthansa", "COM:COMDTY_WTI_USD", "EQ:EquityModels",
            "CR:CreditModels", "COM:CommodityModels"} <= set(source.unsupported_factor_families)
    assert any(item.startswith("IR:") for item in source.active_calibrations)
    assert any(item.startswith("FX:") for item in source.active_calibrations)
    assert any("CPTY_A" in item for item in source.unresolved_correlations)
    assert any("CPTY_B" in item for item in source.unresolved_correlations)
    with pytest.raises(ExposureSourceError, match="unsupported factors|active calibration|unresolved correlations"):
        source.require_supported_rates_fx_path_model()


def test_duplicate_model_identity_fails_instead_of_disappearing_into_set(tmp_path):
    root = ET.fromstring(FIXTURE.read_bytes())
    models = root.find("./CrossAssetModel/InterestRateModels")
    assert models is not None and len(models)
    models.append(deepcopy(models[0]))
    path = tmp_path / "simulation.xml"
    path.write_bytes(ET.tostring(root))
    with pytest.raises(ExposureSourceError, match="repeats an LGM currency identity"):
        inspect_exposure_simulation_source(path)


def test_simulation_market_currency_order_must_match_cross_asset_model(tmp_path):
    root = ET.fromstring(FIXTURE.read_bytes())
    market = root.find("./Market/Currencies")
    assert market is not None
    currencies = market.findall("./Currency")
    market.remove(currencies[0])
    market.append(currencies[0])
    path = tmp_path / "simulation.xml"
    path.write_bytes(ET.tostring(root))
    with pytest.raises(ExposureSourceError, match="must match CrossAssetModel"):
        inspect_exposure_simulation_source(path)


def test_source_file_resolution_requires_the_selected_simulation_file(tmp_path):
    case_input = tmp_path / "Exposure" / "Input"
    case_input.mkdir(parents=True)
    for name in _SETUP_FILES:
        (case_input / name).write_text("source")
    (case_input / "simulation.xml").write_bytes(FIXTURE.read_bytes())
    entrypoint = case_input / "ore.xml"
    root = ET.Element("ORE")
    setup = ET.SubElement(root, "Setup")
    ET.SubElement(setup, "Parameter", name="asofDate").text = "2024-02-29"
    ET.SubElement(setup, "Parameter", name="inputPath").text = "Input"
    for name in _SETUP_FILES:
        ET.SubElement(setup, "Parameter", name=name).text = name
    analytics = ET.SubElement(root, "Analytics")
    analytic = ET.SubElement(analytics, "Analytic", type="simulation")
    ET.SubElement(analytic, "Parameter", name="active").text = "Y"
    selected = ET.SubElement(analytic, "Parameter", name="simulationConfigFile")
    selected.text = "simulation.xml"

    report_request = read_ore_report_request(root)
    asof, files, simulation = resolve_exposure_source_files(
        entrypoint, root, report_request)
    assert asof.isoformat() == "2024-02-29"
    assert files["simulationFile"] == simulation.path == (case_input / "simulation.xml").resolve()
    assert set(files) == {*_SETUP_FILES, "simulationFile"}

    adjustment_file = case_input / "adjustment.xml"
    adjustment_file.write_text("<CalendarAdjustments/>", encoding="utf-8")
    ET.SubElement(setup, "Parameter", name="calendarAdjustment").text = "adjustment.xml"
    _, selected_files, _ = resolve_exposure_source_files(
        entrypoint, root, read_ore_report_request(root))
    assert selected_files["calendarAdjustment"] == adjustment_file.resolve()

    selected.text = "missing.xml"
    with pytest.raises(ExposureSourceError, match="simulationConfigFile is missing"):
        resolve_exposure_source_files(
            entrypoint, root, read_ore_report_request(root))


def test_explicit_simulation_pricing_engines_must_bind_same_supported_source(tmp_path):
    case_input = tmp_path / "Input"
    case_input.mkdir()
    for name in _SETUP_FILES:
        (case_input / name).write_text("source")
    (case_input / "simulation.xml").write_bytes(FIXTURE.read_bytes())
    entrypoint = case_input / "source.xml"
    root = ET.Element("ORE")
    setup = ET.SubElement(root, "Setup")
    ET.SubElement(setup, "Parameter", name="asofDate").text = "2024-02-29"
    ET.SubElement(setup, "Parameter", name="inputPath").text = "Input"
    for name in _SETUP_FILES:
        ET.SubElement(setup, "Parameter", name=name).text = name
    analytic = ET.SubElement(ET.SubElement(root,"Analytics"), "Analytic", type="simulation")
    ET.SubElement(analytic, "Parameter", name="active").text = "Y"
    ET.SubElement(analytic, "Parameter", name="simulationConfigFile").text = "simulation.xml"

    def resolve():
        return resolve_exposure_source_files(entrypoint, root, read_ore_report_request(root))[1]

    # Native's omitted/empty override falls back to Setup; an explicit
    # equivalent relative path retains precisely the same source binding.
    assert resolve()["pricingEnginesFile"] == (case_input / "pricingEnginesFile").resolve()
    override = ET.SubElement(analytic, "Parameter", name="pricingEnginesFile")
    override.text = "./pricingEnginesFile"
    assert resolve()["pricingEnginesFile"] == (case_input / "pricingEnginesFile").resolve()
    override.text = "missing.xml"
    with pytest.raises(ExposureSourceError, match="simulation pricingEnginesFile is missing"):
        resolve()
    (case_input / "alternate.xml").write_text("different simulation engine")
    override.text = "alternate.xml"
    with pytest.raises(ExposureSourceError, match="distinct simulation pricingEnginesFile"):
        resolve()
