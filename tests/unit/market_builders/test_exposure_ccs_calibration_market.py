"""Selected raw market closure for the original multi-currency CCS example."""
from __future__ import annotations

from tests.fixtures.test_source_roots import NATIVE_ROOT

from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET
from dataclasses import replace

import QuantLib as ql
import pytest

from ingot.adapters.market_inputs.exposure_ccs_calibration_market import (
    ExposureCcsMarketError, build_exposure_ccs_calibration_market,
)
from ingot.adapters.market_inputs.exposure_ccs_yield_recipes import (
    build_ccs_source_yield_curve,
)
from ingot.errors import UnsupportedInputError
from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.market_types import ResolvedMarketRole


INPUT = NATIVE_ROOT / 'Examples/Exposure/Input'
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


def test_typed_calibration_requests_bind_to_selected_market_objects(assembly):
    market = assembly.ccs_calibration_market
    bound = market.bound_calibration_requests
    assert tuple(item.request.factor for item in bound) == market.requests.factor_order
    assert sum(len(item.target_values) for item in bound
               if item.request.family == "IR") == 55
    assert sum(len(item.target_values) for item in bound
               if item.request.family == "FX") == 24
    assert sum(len(item.target_values) for item in bound) == market.requests.target_count == 79
    for item in bound:
        request = item.request
        assert item.target_values == market.target_surface_volatilities[request.factor]
        assert item.discount_curves == tuple(
            market.curve_objects[ref.object_reference] for ref in request.discount_curves)
        if request.family == "IR":
            assert item.volatility_surface is market.swaption_surfaces[
                request.surface.object_reference]
            assert item.source_spot is None
        else:
            assert item.volatility_surface is market.fx_vol_surfaces[
                request.surface.object_reference]
            assert item.source_spot is market.fx_spots[
                request.fx_orientation.source_spot_reference.object_reference]


def test_selected_curves_are_built_or_reported_with_source_reason(assembly):
    market = assembly.ccs_calibration_market
    assert market is not None
    assert len(market.selected_curve_references) == 20
    assert set(market.curve_objects) | set(market.curve_blockers) == set(market.selected_curve_references)
    assert set(market.curve_objects) & set(market.curve_blockers) == set()
    assert market.curve_quote_key_sha256
    assert set(market.curve_quote_key_sha256) == set(market.curve_max_abs_quote_residual)
    assert all(value < 1e-8 for value in market.curve_max_abs_quote_residual.values())
    assert len(market.curve_objects) == 20
    assert len(market.curve_blockers) == 0
    # Resettable basis helpers use the shared source recipe and remain in the
    # selected market closure with their quote evidence.
    assert len(market.curve_max_abs_quote_residual) == 20
    assert set(assembly.curve_quote_evidence) <= set(market.curve_quote_key_sha256)
    assert all(assembly.curve_quote_evidence[reference] == (
        market.curve_quote_key_sha256[reference], market.curve_max_abs_quote_residual[reference])
        for reference in assembly.curve_quote_evidence)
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
    assert {"Yield/CHF/CHF-IN-EUR", "Yield/GBP/GBP-IN-EUR"} <= set(market.curve_objects)
    assert not market.curve_blockers
    assert market.curve_max_abs_quote_residual["Yield/EUR/EUR12M"] < 1e-8
    assert market.curve_max_abs_quote_residual["Yield/USD/USDBMA"] < 1e-8
    assert "fixingDataFile" in market.source_sha256
    assert "Yield/USD/USDBMA" in market.curve_quote_key_sha256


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


def test_resettable_fx_basis_rebuilds_renamed_curve_and_off_pillar_rates(assembly, tmp_path):
    market = assembly.ccs_calibration_market
    original = "Yield/USD/USD-IN-EUR"
    renamed = "Yield/USD/ALIAS-COLLATERAL-CURVE"
    source = assembly.source_files["curveConfigFile"]
    config = ET.parse(source)
    node = next(item for item in config.getroot().findall("./YieldCurves/YieldCurve")
                if item.findtext("./CurveId") == "USD-IN-EUR")
    node.find("./CurveId").text = "ALIAS-COLLATERAL-CURVE"
    config_file = tmp_path / "renamed-cross-currency.xml"
    config.write(config_file, encoding="utf-8", xml_declaration=True)

    available = {reference: curve for reference, curve in market.curve_objects.items()
                 if reference != original}
    recipe = build_ccs_source_yield_curve(
        reference=renamed, asof=assembly.asof,
        curve_config_file=config_file,
        conventions_file=assembly.source_files["conventionsFile"],
        market_file=assembly.source_files["marketDataFile"],
        available_curves=available, selected_spots=market.fx_spots,
    )
    native_market_curve = market.curve_objects[original]
    off_pillar_dates = (ql.Date(5, 2, 2017), ql.Date(18, 6, 2022),
                        ql.Date(29, 9, 2031), ql.Date(11, 11, 2049),
                        ql.Date(5, 2, 2066))
    assert max(abs(recipe.curve.discount(day) - native_market_curve.discount(day))
               for day in off_pillar_dates) < 1e-13
    assert max(abs(pillar.residual) for pillar in recipe.pillars) < 1e-8


def test_eur12m_two_swap_basis_reprices_source_deposits_and_4m_tenor(assembly):
    market = assembly.ccs_calibration_market
    recipe = build_ccs_source_yield_curve(
        reference="Yield/EUR/EUR12M", asof=assembly.asof,
        curve_config_file=assembly.source_files["curveConfigFile"],
        conventions_file=assembly.source_files["conventionsFile"],
        market_file=assembly.source_files["marketDataFile"],
        available_curves=market.curve_objects,
    )
    deposits = [row for row in recipe.pillars if row.quote_key.startswith("MM/RATE/")]
    basis = [row for row in recipe.pillars if row.quote_key.startswith("BASIS_SWAP/")]
    four_month = next(row for row in deposits if row.quote_key.endswith("/4M"))
    assert len(deposits) == 13
    assert len(basis) == 14
    assert four_month.quote_key == "MM/RATE/EUR/2D/4M"
    assert abs(four_month.residual) < 1e-8
    assert max(abs(row.residual) for row in recipe.pillars) < 1e-8
    assert recipe.curve.referenceDate() == ql.Date.from_date(assembly.asof)
    assert recipe.curve.discount(recipe.curve.referenceDate()) == pytest.approx(1.0)


def test_eur12m_two_swap_basis_uses_renamed_curve_and_configured_sign(assembly, tmp_path):
    market = assembly.ccs_calibration_market
    curve_config = ET.parse(assembly.source_files["curveConfigFile"])
    curve_node = next(node for node in curve_config.getroot().findall("./YieldCurves/YieldCurve")
                      if node.findtext("./CurveId") == "EUR12M")
    curve_node.find("./CurveId").text = "EUR12M_ALT"
    curve_node.find("./Segments/Simple/ProjectionCurve").text = "EUR12M_ALT"
    curve_node.find("./Segments/TenorBasis/ProjectionCurvePay").text = "EUR12M_ALT"
    curve_file = tmp_path / "curveconfig.xml"
    curve_config.write(curve_file, encoding="utf-8", xml_declaration=True)

    conventions = ET.parse(assembly.source_files["conventionsFile"])
    node = next(item for item in conventions.getroot().findall("./TenorBasisTwoSwap")
                if item.findtext("./Id") == "EUR-EURIBOR-6M-12M-BASIS-CONVENTIONS")
    node.find("./LongMinusShort").text = "false"
    conventions_file = tmp_path / "conventions.xml"
    conventions.write(conventions_file, encoding="utf-8", xml_declaration=True)
    recipe = build_ccs_source_yield_curve(
        reference="Yield/EUR/EUR12M_ALT", asof=assembly.asof,
        curve_config_file=curve_file, conventions_file=conventions_file,
        market_file=assembly.source_files["marketDataFile"],
        available_curves=market.curve_objects,
    )
    assert len(recipe.pillars) == 27
    assert max(abs(row.residual) for row in recipe.pillars) < 1e-8
    assert recipe.curve.discount(ql.Date.from_date(assembly.asof)) == pytest.approx(1.0)


def test_eur12m_two_swap_basis_rejects_missing_selected_short_index_curve(assembly):
    market = assembly.ccs_calibration_market
    available = dict(market.curve_objects)
    available.pop("Yield/EUR/EUR6M")
    with pytest.raises(UnsupportedInputError, match="Yield/EUR/EUR6M"):
        build_ccs_source_yield_curve(
            reference="Yield/EUR/EUR12M", asof=assembly.asof,
            curve_config_file=assembly.source_files["curveConfigFile"],
            conventions_file=assembly.source_files["conventionsFile"],
            market_file=assembly.source_files["marketDataFile"],
            available_curves=available,
        )


def test_usdbma_basis_reprices_with_source_fixings_and_restores_ql_history(assembly):
    market = assembly.ccs_calibration_market
    libor = ql.USDLibor(ql.Period(3, ql.Months))
    bma = ql.BMAIndex()

    def history(index):
        series = index.timeSeries()
        return tuple((day.ISO(), float(value))
                     for day, value in zip(series.dates(), series.values()))

    original = (history(libor), history(bma))
    recipe = build_ccs_source_yield_curve(
        reference="Yield/USD/USDBMA", asof=assembly.asof,
        curve_config_file=assembly.source_files["curveConfigFile"],
        conventions_file=assembly.source_files["conventionsFile"],
        market_file=assembly.source_files["marketDataFile"],
        fixings_file=assembly.source_files["fixingDataFile"],
        available_curves=market.curve_objects,
    )
    assert len(recipe.pillars) == 16
    assert max(abs(row.residual) for row in recipe.pillars) < 1e-8
    assert recipe.curve.referenceDate() == ql.Date.from_date(assembly.asof)
    assert recipe.curve.discount(recipe.curve.referenceDate()) == pytest.approx(1.0)
    assert (history(libor), history(bma)) == original


def test_usdbma_basis_requires_source_fixings(assembly):
    market = assembly.ccs_calibration_market
    with pytest.raises(UnsupportedInputError, match="source fixingDataFile"):
        build_ccs_source_yield_curve(
            reference="Yield/USD/USDBMA", asof=assembly.asof,
            curve_config_file=assembly.source_files["curveConfigFile"],
            conventions_file=assembly.source_files["conventionsFile"],
            market_file=assembly.source_files["marketDataFile"],
            available_curves=market.curve_objects,
        )


def test_usdbma_basis_rejects_missing_bma_fixing(assembly, tmp_path):
    market = assembly.ccs_calibration_market
    original = assembly.source_files["fixingDataFile"].read_text(encoding="utf-8")
    altered = tmp_path / "fixings.txt"
    altered.write_text("\n".join(
        line for line in original.splitlines() if " USD-SIFMA " not in line) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(UnsupportedInputError, match="source fixing history is missing 'USD-SIFMA'"):
        build_ccs_source_yield_curve(
            reference="Yield/USD/USDBMA", asof=assembly.asof,
            curve_config_file=assembly.source_files["curveConfigFile"],
            conventions_file=assembly.source_files["conventionsFile"],
            market_file=assembly.source_files["marketDataFile"],
            fixings_file=altered, available_curves=market.curve_objects,
        )


def test_source_yield_recipe_pins_and_restores_ql_coupon_policy(assembly):
    market = assembly.ccs_calibration_market
    assert market is not None
    settings = ql.Settings.instance()
    original_date = settings.evaluationDate
    original_policy = ql.IborCoupon.usingAtParCoupons()
    observations = []
    caller_date = ql.Date(17, ql.January, 2020)
    try:
        for caller_policy in (False, True):
            settings.evaluationDate = caller_date
            (ql.IborCoupon.createAtParCoupons if caller_policy
             else ql.IborCoupon.createIndexedCoupons)()
            recipe = build_ccs_source_yield_curve(
                reference="Yield/CHF/CHF3M", asof=assembly.asof,
                curve_config_file=assembly.source_files["curveConfigFile"],
                conventions_file=assembly.source_files["conventionsFile"],
                market_file=assembly.source_files["marketDataFile"],
                available_curves={
                    "Yield/CHF/CHF1D": market.curve_objects["Yield/CHF/CHF1D"],
                },
            )
            assert settings.evaluationDate == caller_date
            assert ql.IborCoupon.usingAtParCoupons() is caller_policy
            observations.append(tuple(
                (day.ISO(), float(recipe.curve.discount(day)))
                for day in recipe.curve.dates()
            ))
        assert [row[0] for row in observations[0]] == [row[0] for row in observations[1]]
        assert [row[1] for row in observations[0]] == pytest.approx(
            [row[1] for row in observations[1]], rel=0.0, abs=1e-13)
    finally:
        settings.evaluationDate = original_date
        (ql.IborCoupon.createAtParCoupons if original_policy
         else ql.IborCoupon.createIndexedCoupons)()


def test_configured_chf_and_gbp_cross_currency_curves_reprice_raw_quotes(assembly):
    market = assembly.ccs_calibration_market
    assert market is not None
    available = {
        reference: curve for reference, curve in market.curve_objects.items()
        if reference not in {"Yield/CHF/CHF-IN-EUR", "Yield/GBP/GBP-IN-EUR"}
    }
    expected = {
        "Yield/CHF/CHF-IN-EUR": ("EUR/CHF", 10, 2),
        "Yield/GBP/GBP-IN-EUR": ("EUR/GBP", 15, 4),
    }
    for reference, (pair, count, forward_count) in expected.items():
        recipe = build_ccs_source_yield_curve(
            reference=reference, asof=assembly.asof,
            curve_config_file=assembly.source_files["curveConfigFile"],
            conventions_file=assembly.source_files["conventionsFile"],
            market_file=assembly.source_files["marketDataFile"],
            available_curves=available, selected_spots=market.fx_spots,
        )
        assert len(recipe.pillars) == count
        assert sum(pillar.quote_key.startswith("FXFWD/")
                   for pillar in recipe.pillars) == forward_count
        assert sum(pillar.quote_key.startswith("CC_BASIS_SWAP/")
                   for pillar in recipe.pillars) == count - forward_count
        assert max(abs(pillar.residual) for pillar in recipe.pillars) < 1e-8
        assert recipe.curve.referenceDate() == ql.Date.from_date(assembly.asof)
        assert recipe.curve.discount(ql.Date.from_date(assembly.asof)) == pytest.approx(1.0)
        assert recipe.pillars[-1].quote_key.split("/")[2] == "EUR"
        assert {pillar.quote_key.split("/")[4] for pillar in recipe.pillars
                if pillar.quote_key.startswith("CC_BASIS_SWAP/")} == {pair.split("/")[1]}


def test_cross_currency_recipe_rejects_unselected_spot_orientation_and_projection(assembly):
    market = assembly.ccs_calibration_market
    assert market is not None
    wrong_spots = dict(market.fx_spots)
    wrong_spots["FX/EUR/CHF"] = market.fx_spots["FX/EUR/GBP"]
    arguments = {
        "reference": "Yield/CHF/CHF-IN-EUR", "asof": assembly.asof,
        "curve_config_file": assembly.source_files["curveConfigFile"],
        "conventions_file": assembly.source_files["conventionsFile"],
        "market_file": assembly.source_files["marketDataFile"],
        "available_curves": market.curve_objects,
    }
    with pytest.raises(UnsupportedInputError, match="not selected with that orientation"):
        build_ccs_source_yield_curve(**arguments, selected_spots=wrong_spots)
    without_domestic_projection = {
        key: curve for key, curve in market.curve_objects.items()
        if key != "Yield/CHF/CHF3M"
    }
    with pytest.raises(UnsupportedInputError, match="Yield/CHF/CHF3M"):
        build_ccs_source_yield_curve(
            **{**arguments, "available_curves": without_domestic_projection},
            selected_spots=market.fx_spots,
        )


def test_cross_currency_recipe_rejects_resettable_basis_conventions(assembly, tmp_path):
    market = assembly.ccs_calibration_market
    assert market is not None
    conventions = ET.parse(assembly.source_files["conventionsFile"])
    node = next(item for item in conventions.getroot().findall("./CrossCurrencyBasis")
                if item.findtext("./Id") == "EUR-CHF-XCCY-BASIS-CONVENTIONS")
    ET.SubElement(node, "IsResettable").text = "Y"
    conventions_file = tmp_path / "conventions.xml"
    conventions.write(conventions_file, encoding="utf-8", xml_declaration=True)
    with pytest.raises(UnsupportedInputError, match="resettable cross-currency basis requires a resettable flat index"):
        build_ccs_source_yield_curve(
            reference="Yield/CHF/CHF-IN-EUR", asof=assembly.asof,
            curve_config_file=assembly.source_files["curveConfigFile"],
            conventions_file=conventions_file,
            market_file=assembly.source_files["marketDataFile"],
            available_curves=market.curve_objects, selected_spots=market.fx_spots,
        )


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
    with pytest.raises(ExposureCcsMarketError, match="selected ORE market quote is missing"):
        build_exposure_ccs_calibration_market(
            simulation_file=assembly.simulation_source.path,
            curve_config_file=assembly.source_files["curveConfigFile"],
            conventions_file=assembly.source_files["conventionsFile"],
            market_config_file=assembly.source_files["marketConfigFile"],
            market_data_file=altered, asof=assembly.asof, market_roles=roles,
            existing_curves=assembly.available_curves,
        )


def test_missing_fixing_source_file_fails_closed(assembly, tmp_path):
    roles = {name: role.selector for name, role in assembly.roles.items()}
    with pytest.raises(ExposureCcsMarketError, match="fixingDataFile"):
        build_exposure_ccs_calibration_market(
            simulation_file=assembly.simulation_source.path,
            curve_config_file=assembly.source_files["curveConfigFile"],
            conventions_file=assembly.source_files["conventionsFile"],
            market_config_file=assembly.source_files["marketConfigFile"],
            market_data_file=assembly.source_files["marketDataFile"],
            fixing_data_file=tmp_path / "missing-fixings.txt",
            asof=assembly.asof, market_roles=roles,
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
    original_fixings = assembly.source_files["fixingDataFile"]
    altered_fixings = tmp_path / "fixings.txt"
    altered_fixings.write_bytes(original_fixings.read_bytes() + b"\n# changed after construction\n")
    with pytest.raises(ExposureCcsMarketError, match="fixingDataFile"):
        market.assert_sources_unchanged({"fixingDataFile": altered_fixings})

def test_inccy_fallback_and_explicit_discount_by_both_market_assemblies(assembly, tmp_path):
    """Calibrate the actual selected 3M FX curve; a wrong-currency fit is not valid."""
    from ingot.adapters.ore_exposure_errors import ExposureMarketAssemblyError
    from ingot.adapters.ore_exposure_requirements import portfolio_market_requirements
    from ingot.adapters.ore_exposure_selected_market import build_selected_exposure_market

    # Use the source's EUR collateralised-in-USD curve, restricted to its
    # FX-forward segment with its DiscountCurve ID omitted (ORE inCcy fallback).
    config = ET.parse(assembly.source_files["curveConfigFile"])
    target = next(node for node in config.getroot().findall("./YieldCurves/YieldCurve")
                  if node.findtext("CurveId") == "EUR-IN-USD")
    segments = target.find("Segments")
    for segment in tuple(segments):
        if segment.findtext("Type") != "FX Forward":
            segments.remove(segment)
        else:
            segment.find("DiscountCurve").text = None
    config_file = tmp_path / "curveconfig.xml"
    config.write(config_file)
    reference = "Yield/EUR/EUR-IN-USD"

    roles = {name: role.selector for name, role in assembly.roles.items()}
    pricing = roles["pricing"]
    objects = dict(pricing.objects)
    discounts = objects["DiscountingCurves"]
    objects["DiscountingCurves"] = replace(discounts, values=dict(discounts.values) | {"EUR": reference})
    roles["pricing"] = replace(pricing, objects=objects)

    source = dict(assembly.source_files)
    source["curveConfigFile"] = config_file
    source["marketConfigFile"] = tmp_path / "todaysmarket.xml"
    market = ET.parse(assembly.source_files["marketConfigFile"])
    root = market.getroot()
    # Select an independent inCcy role without altering the ordinary
    # pricing/simulation/calibration configurations or their references.
    config_node = ET.SubElement(root, "Configuration", id="inccy")
    ET.SubElement(config_node, "DiscountingCurvesId").text = "native-discount-test"
    group = ET.SubElement(root, "DiscountingCurves", id="native-discount-test")
    native_discount = next(node for node in root.findall("./DiscountingCurves")
                           if node.get("id") == "ois")
    for child in native_discount:
        ET.SubElement(group, child.tag, child.attrib).text = child.text
    usd = next(child for child in group if child.get("currency") == "USD")
    requirements = portfolio_market_requirements(source["portfolioFile"], "EUR")

    def selected_market():
        return build_selected_exposure_market(source, assembly.asof, roles, requirements, ())

    def calibration_market():
        return build_exposure_ccs_calibration_market(
            simulation_file=source["simulationFile"], curve_config_file=source["curveConfigFile"],
            conventions_file=source["conventionsFile"], market_config_file=source["marketConfigFile"],
            market_data_file=source["marketDataFile"], fixing_data_file=source["fixingDataFile"],
            asof=assembly.asof, market_roles=roles, existing_curves=assembly.available_curves,
        )

    # Both routes must independently validate the configured role, including
    # the deceptive case where the reference itself is correctly labelled.
    for wrong, diagnostic in (
        ("Yield/EUR/EUR1D", "currency differs from its role"),
        ("Yield/USD/EUR1D", "currency differs from its configured curve"),
    ):
        usd.text = wrong
        market.write(source["marketConfigFile"])
        for build in (selected_market, calibration_market):
            with pytest.raises(ExposureMarketAssemblyError, match=diagnostic):
                build()

    usd.text = "Yield/USD/USD1D"
    market.write(source["marketConfigFile"])
    selected = selected_market()
    calibration = calibration_market()
    assert reference not in selected.blockers
    assert reference not in calibration.curve_blockers
    day = ql.Date.from_date(assembly.asof) + ql.Period("3M")
    assert selected.curves[reference].discount(day) == pytest.approx(
        calibration.curve_objects[reference].discount(day), rel=1e-12)

    # An explicitly configured dependency must not request an unrelated
    # inCcy/default market role. Use the exact same USD discount curve and
    # raw FX quotes, and remove the redundant configuration completely.
    segments.find("./CrossCurrency/DiscountCurve").text = "USD1D"
    config.write(config_file)
    root.remove(config_node)
    root.remove(group)
    for node in root.findall("./Configuration"):
        if node.get("id") == "default":
            root.remove(node)
    market.write(source["marketConfigFile"])
    expected = selected.curves[reference].discount(day)
    explicit_selected = selected_market()
    explicit_calibration = calibration_market()
    assert reference not in explicit_selected.blockers
    assert reference not in explicit_calibration.curve_blockers
    assert explicit_selected.curves[reference].discount(day) == pytest.approx(expected, rel=1e-12)
    assert explicit_calibration.curve_objects[reference].discount(day) == pytest.approx(expected, rel=1e-12)

    # An explicit ID pointing to the wrong currency still must not produce
    # a built curve, even though it no longer needs to resolve inCcy.
    segments.find("./CrossCurrency/DiscountCurve").text = "EUR1D"
    config.write(config_file)
    wrong_explicit_selected = selected_market()
    wrong_explicit_calibration = calibration_market()
    assert reference in wrong_explicit_selected.blockers
    assert reference in wrong_explicit_calibration.curve_blockers
    segments.find("./CrossCurrency/DiscountCurve").text = "USD1D"
    config.write(config_file)

    # Exercise the top-level raw XML market assembly too, not merely the two
    # internal closures. Keep the actual source portfolio and other role
    # selections intact; give pricing its own explicitly configured group.
    from shutil import copy2
    original_pricing = next(node for node in root.findall("./Configuration")
                            if node.get("id") == pricing.selected_configuration)
    pricing_config = ET.SubElement(root, "Configuration", id="explicit-pricing-test")
    for child in original_pricing:
        ET.SubElement(pricing_config, child.tag).text = (
            "explicit-pricing-curves" if child.tag == "DiscountingCurvesId" else child.text)
    pricing_group = ET.SubElement(root, "DiscountingCurves", id="explicit-pricing-curves")
    for key, value in roles["pricing"].objects["DiscountingCurves"].values.items():
        ET.SubElement(pricing_group, "DiscountingCurve", currency=key).text = value
    market.write(source["marketConfigFile"])

    case_dir = tmp_path / "case"
    input_dir = case_dir / "Input"
    input_dir.mkdir(parents=True)
    entrypoint = case_dir / "ore.xml"
    raw = ET.parse(assembly.entrypoint)
    setup = raw.find("Setup")
    for node in setup.findall("./Parameter"):
        name = node.get("name")
        if name in source:
            node.text = str(source[name])
        elif name == "currencyConfiguration":
            assert assembly.currency_configuration_evidence is not None
            node.text = assembly.currency_configuration_evidence.source_path
    raw.find("./Markets/Parameter[@name='pricing']").text = "explicit-pricing-test"
    # The independent curves report selected default; it is not required
    # for this market-assembly regression.
    raw.find("./Analytics/Analytic[@type='curves']/Parameter[@name='configuration']").text = (
        pricing.selected_configuration)
    simulation = raw.find("./Analytics/Analytic[@type='simulation']")
    sim_copy = input_dir / "simulation.xml"
    copy2(source["simulationFile"], sim_copy)
    simulation.find("./Parameter[@name='simulationConfigFile']").text = sim_copy.name
    simulation.find("./Parameter[@name='pricingEnginesFile']").text = str(source["pricingEnginesFile"])
    raw.write(entrypoint)

    full = assemble_exposure_market(entrypoint)
    assert full.roles["pricing"].selector.objects["DiscountingCurves"].values["EUR"] == reference
    assert full.roles["pricing"].discount_curves["EUR"].discount(day) == pytest.approx(expected, rel=1e-12)
    assert full.ccs_calibration_market is not None
    assert full.ccs_calibration_market.curve_objects[reference].discount(day) == pytest.approx(expected, rel=1e-12)


def test_basis_pillar_owns_selected_histories_and_restores_on_failure(assembly, tmp_path, monkeypatch):
    from ingot.adapters.market_inputs import exposure_ccs_yield_cross_currency_basis as basis
    from ingot.adapters.ore_fixing_selection import select_fixing_source
    from ingot.market_builders.helper_fixings import index_history

    market = assembly.ccs_calibration_market
    path = tmp_path / "fixings.txt"
    asof = assembly.asof
    today = ql.Date.from_date(asof)
    source = f"{asof} EUR-EURIBOR-3M 0.02000\n{asof} GBP-LIBOR-3M 0.01500\n"
    path.write_text(source)
    flat, spread = (basis._term_index(name, ql.YieldTermStructureHandle())
                    for name in ("EUR-EURIBOR-3M", "GBP-LIBOR-3M"))
    reference = "Yield/GBP/GBP-IN-EUR"

    def build(cutoff):
        selection = select_fixing_source(path, asof=asof, imply_today=True, cutoff=cutoff)
        return build_ccs_source_yield_curve(
            reference=reference, asof=asof,
            curve_config_file=assembly.source_files["curveConfigFile"],
            conventions_file=assembly.source_files["conventionsFile"],
            market_file=assembly.source_files["marketDataFile"],
            available_curves={k: v for k, v in market.curve_objects.items() if k != reference},
            selected_spots=market.fx_spots, fixing_selection=selection,
        ).pillars

    solve = basis.solve_monotone_discount_pillar
    trials = []
    def observed(**kwargs):
        trials.append((tuple(flat.timeSeries().values()), tuple(spread.timeSeries().values())))
        return solve(**kwargs)

    with index_history(flat, {today: .11}), index_history(spread, {today: .22}):
        monkeypatch.setattr(basis, "solve_monotone_discount_pillar", observed)
        first = build(asof)
        assert trials and set(trials) == {((.02,), (.015,))}
        trials.clear()
        other = build(None)
        assert trials and set(trials) == {((), ())}
        assert first != other
        assert build(asof) == first
        assert flat.timeSeries()[today] == .11 and spread.timeSeries()[today] == .22

        def interrupt(**kwargs):
            assert flat.timeSeries()[today] == .02 and spread.timeSeries()[today] == .015
            raise RuntimeError("interrupted pillar")

        monkeypatch.setattr(basis, "solve_monotone_discount_pillar", interrupt)
        with pytest.raises(RuntimeError, match="interrupted pillar"):
            build(asof)
        assert flat.timeSeries()[today] == .11 and spread.timeSeries()[today] == .22

        def mutate(**kwargs):
            result = solve(**kwargs)
            path.write_text(source + "# changed during solve\n")
            return result

        monkeypatch.setattr(basis, "solve_monotone_discount_pillar", mutate)
        with pytest.raises(UnsupportedInputError, match="fixing source changed"):
            build(asof)
        assert flat.timeSeries()[today] == .11 and spread.timeSeries()[today] == .22


def test_helper_source_checked_once_per_snapshot_but_each_role_bound(assembly, tmp_path, monkeypatch):
    import os
    from ingot.adapters.ore_exposure_errors import ExposureMarketAssemblyError

    use = assembly.selected_helper_currency_uses[0]
    path = (tmp_path / use.source_file).resolve()
    raw = assembly.source_files[use.source_file].read_bytes()
    path.write_bytes(raw)
    stat = path.stat()
    sources = {**assembly.source_files, use.source_file: path}
    # Isolate the assembly's own pass from the calibration market's independent pass.
    selected = replace(assembly, source_files=sources, ccs_calibration_market=None,
                       selected_helper_currency_uses=(use,) * 32)
    original = Path.read_bytes
    reads = []

    def counted(source):
        if source == path:
            reads.append(source)
        return original(source)

    monkeypatch.setattr(Path, "read_bytes", counted)
    selected.assert_sources_unchanged()
    assert reads == [path]
    stale = replace(use, source_sha256="a" * 64)
    with pytest.raises(ExposureMarketAssemblyError, match="source binding differs"):
        replace(selected, selected_helper_currency_uses=(use, stale)).assert_sources_unchanged()
    path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    with pytest.raises(ExposureMarketAssemblyError, match="source changed"):
        selected.assert_sources_unchanged()
