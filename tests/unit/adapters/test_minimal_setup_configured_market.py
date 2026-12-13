from __future__ import annotations

from tests.fixtures.test_source_roots import PYTHONORE_ROOT

from copy import deepcopy
from dataclasses import replace
from datetime import date
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import QuantLib as ql
import pytest

from ingot.adapters.market_inputs.exposure_ccs_ir_calibration import (
    CcsIrCalibrationBasket, fit_exposure_ccs_ir_basket,
)
from ingot.adapters.model_inputs.calibration_request_types import (
    CalibrationParameterRequest, CalibrationTargetRequest, FactorCalibrationRequest,
    MarketObjectReference,
)
from ingot.adapters.minimal_setup_configured_market import (
    build_minimal_setup_configured_market,
)
from ingot.adapters.model_inputs.minimal_setup import (
    resolve_minimal_setup_lgm_calibration,
    resolve_minimal_setup_run_model_context,
)
from ingot.errors import UnsupportedInputError
from ingot.calibration.lgm import (
    LGMCalibrationSpec, SwaptionConvention, SwaptionQuote, compile_lgm_basket,
    source_curve_digest,
)
from ingot.calibration.lgm.types import SwaptionModelProfile
from ingot.domain import CashflowSpec
from ingot.ore_definitions.types import PeriodSpec
from ingot.scenario_pricing import price_named_index_swap_paths
from ingot.simulation import (
    LGMParams, MultiCcyLgmParams, SimulationConfig, SimulationGrid, simulate,
)


SOURCE_INPUT = PYTHONORE_ROOT / 'Examples/MinimalSetup/Input'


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
    swaption_vols = market.find("./SwaptionVolatilities[@id='default']")
    ET.SubElement(
        swaption_vols, "SwaptionVolatility", {"currency": domestic},
    ).text = f"SwaptionVolatility/{domestic}/SYNTHETIC"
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


def test_configured_usd_market_fits_synthetic_ccs_ir_quote_and_prices_named_coupon(tmp_path):
    """Pass selected USD curves through the shared fitter and path pricer.

    The normal-vol quote and one-period swap are explicit synthetic validation
    inputs. This is not a complete ORE surface or MinimalSetup XVA run.
    """
    input_path = _configured_case(tmp_path / "USD-CHF-calibration", "USD", "CHF")
    model_context = resolve_minimal_setup_run_model_context(input_path)
    market = build_minimal_setup_configured_market(
        input_path, market_role_name="lgmcalibration", model_context=model_context)
    asof = date(2016, 2, 5)
    expiry = date(2017, 2, 6)
    swap_start = date(2017, 2, 8)
    swap_end = date(2019, 2, 8)
    curve_views = market.currency_curve_views(
        "USD", "USD-LIBOR-6M", through_date=swap_end)
    curve_views.validate(market)
    with pytest.raises(ValueError, match="selected market roles"):
        replace(curve_views, simulation_sha256="0" * 64)
    discount = curve_views.discount_curve
    projection = curve_views.projection_curve
    role = market.selected_role

    def object_reference(object_type: str, object_key: str) -> MarketObjectReference:
        mapping = role.objects[object_type]
        return MarketObjectReference(
            role=role.role,
            requested_configuration=role.requested_configuration,
            selected_configuration=role.selected_configuration,
            object_type=object_type,
            selected_section_id=mapping.selected_id,
            source_section_id=mapping.source_ids[object_key],
            object_key=object_key,
            object_reference=mapping.values[object_key],
        )

    surface = object_reference("SwaptionVolatilities", "USD")
    discount_reference = object_reference("DiscountingCurves", "USD")
    projection_reference = object_reference("IndexForwardingCurves", "USD-LIBOR-6M")
    source_configuration = next(
        item for item in model_context.model.cross_asset.rate_models
        if item.currency == "USD")
    parameter = CalibrationParameterRequest(
        "Volatility", source_configuration.value("Volatility/ParamType"),
        source_configuration.value("CalibrationType"),
        tuple(float(value.strip()) for value in
              source_configuration.value("Volatility/InitialValue").split(",")),
        tuple(float(value.strip()) for value in
              source_configuration.value("Volatility/TimeGrid").split(",")),
        (PeriodSpec(1, "Y", "1Y"),),
        "one synthetic 1Y target; not the full configured ORE basket",
        "selected calibration discount curve timeFromReference",
    )
    target = CalibrationTargetRequest(
        0, PeriodSpec(1, "Y", "1Y"), PeriodSpec(2, "Y", "2Y"),
        "ATM", None, surface, expiry, "explicit synthetic quote date",
    )
    request = FactorCalibrationRequest(
        "IR:USD", "IR", "USD", source_configuration.qualifier,
        source_configuration.cloned_from, source_configuration,
        source_configuration.value("CalibrationType"), (parameter,), (target,),
        surface, (discount_reference,),
    )
    quote = SwaptionQuote(
        "synthetic-usd-1y-2y", expiry, swap_start, swap_end, None, 0.01,
        provenance="synthetic-test-quote; not an ORE raw market quote",
        volatility_reference_date=asof,
    )
    convention = SwaptionConvention(SwaptionModelProfile(
        "USD", "US", "USD-CMS-2Y", "USD-LIBOR-6M"))
    instrument = compile_lgm_basket(
        (quote,), asof, discount, projection, convention)[0]
    spec = LGMCalibrationSpec(
        asof, float(source_configuration.value("Reversion/InitialValue")),
        discount.day_counter, source_curve_digest(discount),
        quadrature_order=96, bracket_steps=48,
    )
    source_hashes = tuple(sorted((
        *market.source_hashes,
        ("simulation.xml", model_context.source_simulation_sha256),
    )))
    basket = CcsIrCalibrationBasket(
        request, (instrument,), discount, discount_reference.object_reference,
        {instrument.projection_curve_digest: projection},
        (projection_reference.object_reference,), "proRata", spec, source_hashes,
    )
    calibration = fit_exposure_ccs_ir_basket(basket)
    assert calibration.success
    assert calibration.instruments[0].quote.provenance.startswith("synthetic-test-quote")
    assert calibration.price_residuals[0] == pytest.approx(0.0, abs=1e-8)
    assert calibration.projection_curve_digests == (source_curve_digest(projection),)

    from ingot.calibration.lgm.ore_exercise_boundary import OreExerciseBoundaryPolicy

    assert request.cloned_from == "DEFAULT"
    source_policy = OreExerciseBoundaryPolicy(
        initial_alpha=request.parameters[0].initial_values[0],
        bootstrap_tolerance=model_context.model.cross_asset.bootstrap_tolerance,
    )
    source_fit = fit_exposure_ccs_ir_basket(replace(basket, ore_exercise_policy=source_policy))
    assert source_fit.success
    assert source_fit.alpha_values == pytest.approx(calibration.alpha_values, abs=1e-9, rel=0)
    assert source_fit.calibration_digest != calibration.calibration_digest

    coupon = instrument.floating_schedule[0]
    cashflow = CashflowSpec(
        "synthetic-usd-coupon", 0, 0, coupon.payment_date,
        coupon.accrual_start, coupon.accrual_end, coupon.coupon_accrual,
        1_000_000.0, True, "USD", index="USD-LIBOR-6M",
        fixing_date=coupon.fixing_date,
        index_maturity_date=coupon.index_maturity_date,
        index_value_date=coupon.value_date,
        index_accrual=coupon.index_accrual,
        index_day_count="Actual/360", coupon_day_count="Actual/360",
    )
    dates = tuple(sorted({
        asof, cashflow.fixing_date, cashflow.accrual_start,
        cashflow.accrual_end, cashflow.pay_date,
        cashflow.index_value_date, cashflow.index_maturity_date,
    }))
    grid = SimulationGrid(dates, tuple(discount.time_from_date(day) for day in dates))
    params = LGMParams(
        calibration.alpha_times, calibration.alpha_values, (),
        (calibration.kappa,), model_reference_date=asof,
        model_day_counter=calibration.model_day_counter,
        provenance=f"calibration:{calibration.calibration_digest}",
    )
    paths = simulate(
        MultiCcyLgmParams({"USD": params}, {}, ((1.0,),)),
        {"USD": discount}, {}, grid,
        SimulationConfig(2, 42, "USD", "USD", "LGM", run_id="synthetic-usd-calibration"),
    )
    values = price_named_index_swap_paths((cashflow,), paths, discount, projection, params)
    forward = (projection.discount_date(coupon.value_date)
               / projection.discount_date(coupon.index_maturity_date) - 1.0) / coupon.index_accrual
    expected = (-cashflow.notional * coupon.coupon_accrual * forward
                * discount.discount_date(coupon.payment_date))
    assert values.values[0] == pytest.approx(expected, rel=0.0, abs=1e-8)
    assert values.rate_projection_convention == "named-index-forward"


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
