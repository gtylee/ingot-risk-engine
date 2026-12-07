from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import QuantLib as ql
import pytest

from ingot.adapters.minimal_setup_configured_market import (
    build_minimal_setup_configured_market,
)
from ingot.adapters.model_inputs.minimal_setup import (
    resolve_minimal_setup_lgm_calibration,
    resolve_minimal_setup_run_model_context,
)
from ingot.errors import UnsupportedInputError


SOURCE_INPUT = Path("/private/tmp/pythonore-e2dff507c/Examples/MinimalSetup/Input")


def _write_xml(path: Path, root: ET.Element) -> None:
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def _configured_case(root: Path, domestic: str, foreign: str,
                    *, alternate_selector: bool = False) -> Path:
    root.mkdir(parents=True)
    input_path = root / "Input"
    shutil.copytree(SOURCE_INPUT, input_path)

    ore_path = input_path / "ore.xml"
    ore = ET.parse(ore_path).getroot()
    ore.find("./Analytics/Analytic[@type='npv']/Parameter[@name='baseCurrency']").text = domestic
    if alternate_selector:
        ore.find("./Markets/Parameter[@name='pricing']").text = "selected_alias"
    _write_xml(ore_path, ore)

    simulation_path = input_path / "simulation.xml"
    simulation = ET.parse(simulation_path).getroot()
    simulation.find("./Parameters/Calendar").text = f"{domestic},{foreign}"
    model = simulation.find("./CrossAssetModel")
    model.find("./DomesticCcy").text = domestic
    currencies = model.find("./Currencies")
    currencies.clear()
    for currency in (domestic, foreign):
        ET.SubElement(currencies, "Currency").text = currency
    rates = model.find("./InterestRateModels")
    for item in tuple(rates):
        if item.get("ccy", "").upper() != "DEFAULT":
            rates.remove(item)
    fx_models = model.find("./ForeignExchangeModels")
    for item in tuple(fx_models):
        if item.get("foreignCcy", "").upper() != "DEFAULT":
            fx_models.remove(item)
    fx_models.find("./CrossCcyLGM/DomesticCcy").text = domestic
    correlations = model.find("./InstantaneousCorrelations")
    if correlations is not None:
        correlations.clear()
    market = simulation.find("./Market")
    if market is not None:
        market.find("./BaseCurrency").text = domestic
        market_currencies = market.find("./Currencies")
        if market_currencies is not None:
            market_currencies.clear()
            for currency in (domestic, foreign):
                ET.SubElement(market_currencies, "Currency").text = currency
        indices = market.find("./Indices")
        if indices is not None:
            indices.clear()
            for currency in (domestic, foreign):
                ET.SubElement(indices, "Index").text = f"{currency}-LIBOR-6M"
    _write_xml(simulation_path, simulation)

    market_path = input_path / "todaysmarket.xml"
    market = ET.parse(market_path).getroot()
    if alternate_selector:
        configuration = deepcopy(market.find("./Configuration[@id='default']"))
        configuration.set("id", "selected_alias")
        market.append(configuration)
    discounts = market.find("./DiscountingCurves[@id='default']")
    for child in tuple(discounts):
        discounts.remove(child)
    for currency in (domestic, foreign):
        item = ET.SubElement(discounts, "DiscountingCurve", {"currency": currency})
        label = "domesticDiscount" if currency == domestic else "foreignDiscount"
        item.text = f"Yield/{currency}/{label}"
    forwards = market.find("./IndexForwardingCurves[@id='default']")
    for child in tuple(forwards):
        forwards.remove(child)
    for currency in (domestic, foreign):
        item = ET.SubElement(forwards, "Index", {"name": f"{currency}-LIBOR-6M"})
        label = "domesticProjection" if currency == domestic else "foreignProjection"
        item.text = f"Yield/{currency}/{label}"
    spots = market.find("./FxSpots[@id='default']")
    for child in tuple(spots):
        spots.remove(child)
    spot = ET.SubElement(spots, "FxSpot", {"pair": f"{domestic}{foreign}"})
    spot.text = f"FX/{domestic}/{foreign}"
    _write_xml(market_path, market)

    conventions_path = input_path / "conventions.xml"
    conventions = ET.parse(conventions_path).getroot()
    fx = conventions.find("./FX[SourceCurrency='EUR'][TargetCurrency='GBP']")
    fx.find("./Id").text = f"{domestic}-{foreign}-SPOT"
    fx.find("./SourceCurrency").text = domestic
    fx.find("./TargetCurrency").text = foreign
    zero_conventions = {
        "EUR-ZERO-CONVENTIONS-TENOR-BASED": "Configured-Domestic-Zero",
        "GBP-ZERO-CONVENTIONS-TENOR-BASED": "Configured-Foreign-Zero",
    }
    for zero in conventions.findall("./Zero"):
        old_id = zero.findtext("./Id")
        if old_id in zero_conventions:
            zero.find("./Id").text = zero_conventions[old_id]
    _write_xml(conventions_path, conventions)

    curve_path = input_path / "curveconfig.xml"
    curves = ET.parse(curve_path).getroot()
    originals = {node.findtext("./CurveId"): node
                 for node in curves.findall("./YieldCurves/YieldCurve")}
    desired = (("EUR1D", domestic, "domesticDiscount", "A360",
                "Configured-Domestic-Zero"),
               ("EUR6M", domestic, "domesticProjection", "A360",
                "Configured-Domestic-Zero"),
               ("GBP1D", foreign, "foreignDiscount", "A365F",
                "Configured-Foreign-Zero"),
               ("GBP6M", foreign, "foreignProjection", "A365F",
                "Configured-Foreign-Zero"))
    selected = curves.find("./YieldCurves")
    selected.clear()
    for original_id, currency, curve_id, day_count, convention_id in desired:
        node = deepcopy(originals[original_id])
        node.find("./CurveId").text = curve_id
        node.find("./Currency").text = currency
        node.find("./Segments/Direct/Conventions").text = convention_id
        node.find("./Segments/Direct/Quotes/Quote").text = (
            f"ZERO/RATE/{currency}/{curve_id}/{day_count}/1Y")
        selected.append(node)
    _write_xml(curve_path, curves)

    quote_path = input_path / "market_20160205_flat.txt"
    quote_path.write_text(
        f"20160205 ZERO/RATE/{domestic}/domesticDiscount/A360/1Y 0.020\n"
        f"20160205 ZERO/RATE/{domestic}/domesticProjection/A360/1Y 0.021\n"
        f"20160205 ZERO/RATE/{foreign}/foreignDiscount/A365F/1Y 0.025\n"
        f"20160205 ZERO/RATE/{foreign}/foreignProjection/A365F/1Y 0.026\n"
        f"20160205 FX/RATE/{domestic}/{foreign} 0.811938\n",
        encoding="utf-8")
    return input_path


@pytest.mark.parametrize(("domestic", "foreign"), [("USD", "CHF"), ("CHF", "USD")])
def test_configured_non_eur_model_builds_distinct_source_selected_curve_roles(
        tmp_path, domestic, foreign):
    input_path = _configured_case(tmp_path / f"{domestic}-{foreign}", domestic, foreign)
    model_context = resolve_minimal_setup_run_model_context(input_path)
    model = model_context.model.cross_asset
    assert model.domestic_currency == domestic
    assert model.currencies == (domestic, foreign)
    assert model.factor_order == (f"IR:{domestic}", f"IR:{foreign}",
                                  f"FX:{foreign}{domestic}")
    assert model.fx_models[0].cloned_from == "DEFAULT"
    config = resolve_minimal_setup_lgm_calibration(
        # Calibration clock is an explicit model input and can differ from the
        # ACT/ACT simulation-process clock.
        input_path, domestic, "ACT/360",
        model_context=model_context)
    assert config.currency == domestic
    assert config.source_simulation_sha256 == model_context.source_simulation_sha256
    foreign_config = resolve_minimal_setup_lgm_calibration(
        input_path, foreign, "ACT/365F", model_context=model_context)
    assert foreign_config.currency == foreign
    assert foreign_config.cloned_from == "DEFAULT"

    closure = build_minimal_setup_configured_market(
        input_path, model_context=model_context)
    closure.validate(model_context)
    assert closure.currency_order == (domestic, foreign)
    assert closure.fx_pairs == ((domestic, foreign),)
    assert closure.snapshot.fx_spots[(domestic, foreign)] == pytest.approx(0.811938)
    assert closure.discount_curve_ids == {
        domestic: "domesticDiscount", foreign: "foreignDiscount"}
    assert closure.projection_curve_ids == {
        f"{domestic}-LIBOR-6M": "domesticProjection",
        f"{foreign}-LIBOR-6M": "foreignProjection"}
    assert closure.discount_curve_ids[domestic] != closure.projection_curve_ids[
        f"{domestic}-LIBOR-6M"]
    assert closure.discount_curve_ids[foreign] != closure.projection_curve_ids[
        f"{foreign}-LIBOR-6M"]
    assert all(abs(residual) < 1e-10 for _, residual in closure.quote_residuals)


def test_configured_market_rejects_changed_selected_market_source(tmp_path):
    input_path = _configured_case(tmp_path / "source-change", "USD", "CHF")
    closure = build_minimal_setup_configured_market(input_path)
    (input_path / "market_20160205_flat.txt").write_text(
        (input_path / "market_20160205_flat.txt").read_text(encoding="utf-8")
        .replace("0.020", "0.021"), encoding="utf-8")
    with pytest.raises(ValueError, match="source changed"):
        closure.validate()


def test_configured_market_follows_renamed_market_selector_and_convention_ids(tmp_path):
    input_path = _configured_case(
        tmp_path / "renamed", "USD", "CHF", alternate_selector=True)
    closure = build_minimal_setup_configured_market(input_path)
    closure.validate()
    assert closure.snapshot.selected_market_role.selected_configuration == "selected_alias"
    assert closure.discount_curve_ids["USD"] == "domesticDiscount"
    assert closure.projection_curve_ids["CHF-LIBOR-6M"] == "foreignProjection"


def test_configured_market_rejects_projection_mapping_collapsed_onto_discount_curve(tmp_path):
    input_path = _configured_case(tmp_path / "collapsed", "USD", "CHF")
    market_path = input_path / "todaysmarket.xml"
    market = ET.parse(market_path).getroot()
    market.find("./IndexForwardingCurves[@id='default']/Index[@name='USD-LIBOR-6M']").text = (
        "Yield/USD/domesticDiscount")
    _write_xml(market_path, market)
    with pytest.raises(UnsupportedInputError, match="separate projection curve"):
        build_minimal_setup_configured_market(input_path)


def test_configured_market_revalidates_curve_economics_not_only_source_labels(tmp_path):
    input_path = _configured_case(tmp_path / "forged", "USD", "CHF")
    closure = build_minimal_setup_configured_market(input_path)
    curve = closure.market.discount_curves["USD"]
    nodes = curve.nodes()
    altered_discounts = [float(value) for _, value in nodes]
    altered_discounts[-1] *= 0.99
    altered_curve = ql.DiscountCurve(
        [date for date, _ in nodes], altered_discounts, curve.dayCounter())
    if curve.allowsExtrapolation():
        altered_curve.enableExtrapolation()
    discount_curves = dict(closure.market.discount_curves)
    discount_curves["USD"] = altered_curve
    forged_market = replace(closure.market, discount_curves=discount_curves)
    forged = replace(closure, market=forged_market)

    with pytest.raises(ValueError, match="economics differ"):
        forged.validate()
