"""Selected raw market closure for the original multi-currency CCS example."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET
from dataclasses import replace

import pytest

from ingot.adapters.market_inputs.exposure_ccs_calibration_market import (
    ExposureCcsMarketError, build_exposure_ccs_calibration_market,
)
from ingot.adapters.market_inputs.exposure_ccs_yield_recipes import (
    build_ccs_source_yield_curve,
)
from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.market_types import ResolvedMarketRole


INPUT = Path("/Users/gordonlee/Documents/Engine/Examples/Exposure/Input")
SHARED = INPUT.parent.parent / "Input"
ORE = INPUT / "ore_ccs.xml"


@pytest.fixture(scope="module")
def assembly():
    if not ORE.is_file():
        pytest.skip("pinned original CCS raw market source unavailable")
    return assemble_exposure_market(ORE)


def test_source_surfaces_spots_and_typed_model_targets_are_complete(assembly):
    market = assembly.ccs_calibration_market
    assert market is not None
    assert market.requests.factor_order == (
        "IR:EUR", "IR:USD", "IR:GBP", "IR:CHF", "IR:JPY",
        "FX:USDEUR", "FX:GBPEUR", "FX:CHFEUR", "FX:JPYEUR",
    )
    assert market.requests.target_count == 79
    assert {key: len(value) for key, value in market.target_surface_volatilities.items()} == {
        "IR:EUR": 11, "IR:USD": 11, "IR:GBP": 11, "IR:CHF": 11, "IR:JPY": 11,
        "FX:USDEUR": 6, "FX:GBPEUR": 6, "FX:CHFEUR": 6, "FX:JPYEUR": 6,
    }
    assert market.factor_surface_references["IR:JPY"] == "SwaptionVolatility/CHF/CHF_SW_N"
    assert market.factor_surface_references["IR:CHF"] == "SwaptionVolatility/CHF/CHF_SW_N"
    assert market.target_surface_volatilities["IR:JPY"] == market.target_surface_volatilities["IR:CHF"]

    assert len(market.swaption_surfaces) == 4
    assert {key: len(surface.quote_keys) for key, surface in market.swaption_surfaces.items()} == {
        "SwaptionVolatility/CHF/CHF_SW_N": 154,
        "SwaptionVolatility/EUR/EUR_SW_N": 154,
        "SwaptionVolatility/GBP/GBP_SW_N": 154,
        "SwaptionVolatility/USD/USD_SW_N": 154,
    }
    assert all(surface.max_abs_quote_residual < 1e-14
               for surface in market.swaption_surfaces.values())
    assert len(market.fx_vol_surfaces) == 4
    assert {surface.pair for surface in market.fx_vol_surfaces.values()} == {
        "EURUSD", "EURGBP", "EURCHF", "EURJPY",
    }
    assert all(surface.max_abs_quote_residual < 1e-14
               for surface in market.fx_vol_surfaces.values())
    for request in market.requests.requests:
        if request.family != "FX":
            continue
        surface = market.fx_vol_surfaces[request.surface.object_reference]
        selected = {item.object_key: item.object_reference for item in request.discount_curves}
        if surface.configured_foreign_curve_reference is None:
            assert surface.foreign_curve_reference == selected[request.currency]
            assert surface.domestic_curve_reference == selected[
                request.source_configuration.domestic_currency]
    explicit = market.fx_vol_surfaces["FXVolatility/EUR/USD/EURUSD"]
    assert explicit.configured_foreign_curve_reference == "Yield/USD/USD1D"
    assert explicit.configured_domestic_curve_reference == "Yield/EUR/EUR1D"
    assert {key: spot.value for key, spot in market.fx_spots.items()} == pytest.approx({
        "FX/EUR/USD": 1.132337, "FX/EUR/GBP": 0.811938,
        "FX/EUR/CHF": 1.125046, "FX/EUR/JPY": 128.15046,
    })
    for request in market.requests.requests:
        if request.fx_orientation is not None:
            source = market.fx_spots[request.fx_orientation.source_spot_reference.object_reference]
            assert request.fx_orientation.invert_spot_to_model
            assert source.pair == request.fx_orientation.source_spot_pair
            assert (1.0 / source.value) > 0

    source_paths = {name: assembly.source_files[name] for name in market.source_sha256}
    assert market.source_sha256 == {
        name: sha256(path.read_bytes()).hexdigest() for name, path in source_paths.items()
    }
    assert set(market.quote_key_sha256) == (
        set(market.swaption_surfaces) | set(market.fx_vol_surfaces) | set(market.fx_spots))


def test_selected_curves_are_built_or_reported_with_source_reason(assembly):
    market = assembly.ccs_calibration_market
    assert market is not None
    assert len(market.selected_curve_references) == 20
    assert set(market.curve_objects) | set(market.curve_blockers) == set(market.selected_curve_references)
    assert set(market.curve_objects) & set(market.curve_blockers) == set()
    assert market.curve_quote_key_sha256
    assert set(market.curve_quote_key_sha256) == set(market.curve_max_abs_quote_residual)
    assert all(value < 1e-8 for value in market.curve_max_abs_quote_residual.values())
    assert len(market.curve_objects) == 16
    assert len(market.curve_blockers) == 4
    assert len(market.curve_max_abs_quote_residual) == 9
    assert {
        "Yield/CHF/CHF1D", "Yield/CHF/CHF3M", "Yield/CHF/CHF6M",
        "Yield/GBP/GBP3M", "Yield/JPY/JPY1D", "Yield/JPY/JPY6M",
    } <= set(market.curve_max_abs_quote_residual)
    assert {
        "Yield/CHF/CHF1D", "Yield/CHF/CHF3M", "Yield/CHF/CHF6M",
        "Yield/GBP/GBP3M", "Yield/JPY/JPY1D", "Yield/JPY/JPY6M",
    } <= set(market.curve_objects)
    assert "Yield/GBP/GBP1D" in market.curve_objects
    assert "Yield/GBP/GBP6M" in market.curve_objects
    assert "Yield/CHF/CHF-IN-EUR" in market.curve_blockers
    assert "Yield/GBP/GBP-IN-EUR" in market.curve_blockers
    assert "FX Forward" in market.curve_blockers["Yield/GBP/GBP-IN-EUR"]
    assert "Tenor Basis Two Swaps" in market.curve_blockers["Yield/EUR/EUR12M"]
    assert "BMA Basis Swap" in market.curve_blockers["Yield/USD/USDBMA"]


def test_source_yield_recipe_resolves_a_renamed_selected_curve(assembly, tmp_path):
    source = assembly.source_files["curveConfigFile"]
    config = ET.parse(source)
    node = next(item for item in config.getroot().findall("./YieldCurves/YieldCurve")
                if item.findtext("CurveId") == "CHF1D")
    node.find("CurveId").text = "ALTCHF1D"
    config_file = tmp_path / "curveconfig.xml"
    config.write(config_file, encoding="utf-8", xml_declaration=True)

    recipe = build_ccs_source_yield_curve(
        reference="Yield/CHF/ALTCHF1D", asof=assembly.asof,
        curve_config_file=config_file,
        conventions_file=assembly.source_files["conventionsFile"],
        market_file=assembly.source_files["marketDataFile"],
        available_curves={
            "Yield/CHF/CHF1D": assembly.ccs_calibration_market.curve_objects[
                "Yield/CHF/CHF1D"],
        },
    )
    assert len(recipe.pillars) == 29
    assert max(abs(pillar.residual) for pillar in recipe.pillars) < 1e-8


def test_market_roles_drive_swaption_alias_without_currency_substitution(assembly, tmp_path):
    source_root = ET.parse(ORE).getroot()
    changed_market = ET.parse(SHARED / "todaysmarket.xml")
    node = changed_market.getroot().find(
        "./SwaptionVolatilities[@id='default']/SwaptionVolatility[@currency='JPY']")
    assert node is not None
    node.text = "SwaptionVolatility/EUR/EUR_SW_N"
    market_file = tmp_path / "todaysmarket.xml"
    changed_market.write(market_file, encoding="utf-8", xml_declaration=True)
    roles = resolve_market_roles(source_root, market_file)
    market = build_exposure_ccs_calibration_market(
        simulation_file=assembly.simulation_source.path,
        curve_config_file=assembly.source_files["curveConfigFile"],
        conventions_file=assembly.source_files["conventionsFile"],
        market_config_file=market_file,
        market_data_file=assembly.source_files["marketDataFile"],
        asof=assembly.asof, market_roles=roles,
        existing_curves=assembly.available_curves,
    )
    assert market.factor_surface_references["IR:JPY"] == "SwaptionVolatility/EUR/EUR_SW_N"
    assert market.target_surface_volatilities["IR:JPY"] == market.target_surface_volatilities["IR:EUR"]
    assert sha256(market_file.read_bytes()).hexdigest() == market.source_sha256["marketConfigFile"]


def test_selected_yield_reference_must_match_curve_config_currency(assembly, tmp_path):
    config = ET.parse(assembly.source_files["curveConfigFile"])
    node = next(item for item in config.getroot().findall("./YieldCurves/YieldCurve")
                if item.findtext("CurveId") == "CHF1D")
    node.find("Currency").text = "GBP"
    config_file = tmp_path / "curveconfig.xml"
    config.write(config_file, encoding="utf-8", xml_declaration=True)
    roles = {name: role.selector for name, role in assembly.roles.items()}
    with pytest.raises(ExposureCcsMarketError, match="differs from configured curve currency"):
        build_exposure_ccs_calibration_market(
            simulation_file=assembly.simulation_source.path,
            curve_config_file=config_file,
            conventions_file=assembly.source_files["conventionsFile"],
            market_config_file=assembly.source_files["marketConfigFile"],
            market_data_file=assembly.source_files["marketDataFile"],
            asof=assembly.asof, market_roles=roles, existing_curves={},
        )


def test_selected_yield_reference_must_match_role_currency(assembly):
    roles: dict[str, ResolvedMarketRole] = {
        name: role.selector for name, role in assembly.roles.items()
    }
    original = roles["fxcalibration"]
    objects = dict(original.objects)
    discount_map = objects["DiscountingCurves"]
    values = dict(discount_map.values)
    values["CHF"] = "Yield/GBP/GBP1D"
    objects["DiscountingCurves"] = replace(discount_map, values=values)
    roles["fxcalibration"] = replace(original, objects=objects)
    with pytest.raises(ExposureCcsMarketError, match="role binding"):
        build_exposure_ccs_calibration_market(
            simulation_file=assembly.simulation_source.path,
            curve_config_file=assembly.source_files["curveConfigFile"],
            conventions_file=assembly.source_files["conventionsFile"],
            market_config_file=assembly.source_files["marketConfigFile"],
            market_data_file=assembly.source_files["marketDataFile"],
            asof=assembly.asof, market_roles=roles, existing_curves={},
        )


@pytest.mark.parametrize(
    ("selector", "reversed_reference"),
    (("FXForeignCurveID", "Yield/EUR/EUR1D"),
     ("FXDomesticCurveID", "Yield/USD/USD1D")),
)
def test_explicit_fx_vol_curves_must_match_selected_fx_role(
    assembly, tmp_path, selector, reversed_reference,
):
    config = ET.parse(assembly.source_files["curveConfigFile"])
    node = next(item for item in config.getroot().findall("./FXVolatilities/FXVolatility")
                if item.findtext("CurveId") == "EURUSD")
    node.find(selector).text = reversed_reference
    config_file = tmp_path / "curveconfig.xml"
    config.write(config_file, encoding="utf-8", xml_declaration=True)
    roles = {name: role.selector for name, role in assembly.roles.items()}
    with pytest.raises(ExposureCcsMarketError, match="not bound by a selected market role"):
        build_exposure_ccs_calibration_market(
            simulation_file=assembly.simulation_source.path,
            curve_config_file=config_file,
            conventions_file=assembly.source_files["conventionsFile"],
            market_config_file=assembly.source_files["marketConfigFile"],
            market_data_file=assembly.source_files["marketDataFile"],
            asof=assembly.asof, market_roles=roles, existing_curves={},
        )


def test_missing_selected_quote_fails_closed(assembly, tmp_path):
    source = assembly.source_files["marketDataFile"]
    raw = source.read_text(encoding="utf-8")
    missing = "SWAPTION/RATE_NVOL/EUR/1M/1Y/ATM"
    altered = tmp_path / "market.txt"
    altered.write_text("\n".join(line for line in raw.splitlines() if missing not in line) + "\n")
    roles = {name: role.selector for name, role in assembly.roles.items()}
    with pytest.raises(ExposureCcsMarketError, match="selected CCS market quote is missing"):
        build_exposure_ccs_calibration_market(
            simulation_file=assembly.simulation_source.path,
            curve_config_file=assembly.source_files["curveConfigFile"],
            conventions_file=assembly.source_files["conventionsFile"],
            market_config_file=assembly.source_files["marketConfigFile"],
            market_data_file=altered, asof=assembly.asof, market_roles=roles,
            existing_curves=assembly.available_curves,
        )


def test_source_snapshot_change_is_detected(assembly, tmp_path):
    market = assembly.ccs_calibration_market
    assert market is not None
    original = assembly.source_files["marketDataFile"]
    altered = tmp_path / "market.txt"
    altered.write_bytes(original.read_bytes() + b"\n# changed after construction\n")
    with pytest.raises(ExposureCcsMarketError, match="marketDataFile"):
        market.assert_sources_unchanged({"marketDataFile": altered})
