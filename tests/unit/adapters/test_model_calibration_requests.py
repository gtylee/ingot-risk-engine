from __future__ import annotations

from tests.fixtures.test_source_roots import NATIVE_ROOT

from dataclasses import replace
from datetime import date
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.model_inputs.calibration_requests import (
    resolve_calibration_requests,
)
from ingot.adapters.model_inputs.cross_asset import parse_ore_simulation_model
from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.market_types import ResolvedMarketRole, ResolvedObjectMapping


ENGINE_EXAMPLES = NATIVE_ROOT / 'Examples'


def _original_ccs():
    ore_file = ENGINE_EXAMPLES / "Exposure/Input/ore_ccs.xml"
    simulation_file = ENGINE_EXAMPLES / "Exposure/Input/simulation_ccs.xml"
    if not ore_file.is_file() or not simulation_file.is_file():
        pytest.skip("pinned original ORE CCS example unavailable")
    ore_root = ET.parse(ore_file).getroot()
    input_dir = ore_file.parent
    market_config = (input_dir / ore_root.find(
        "./Setup/Parameter[@name='marketConfigFile']").text).resolve()
    setup_asof = date.fromisoformat(ore_root.findtext(
        "./Setup/Parameter[@name='asofDate']"))
    model = parse_ore_simulation_model(simulation_file.read_bytes())
    roles = resolve_market_roles(ore_root, market_config)
    return ore_root, simulation_file, model, setup_asof, roles


def _role(name: str, requested: str, selected: str,
          objects: dict[str, ResolvedObjectMapping]) -> ResolvedMarketRole:
    return ResolvedMarketRole(name, requested, selected, objects)


def _mapping(object_type: str, selected_id: str,
             values: dict[str, str], source_ids: dict[str, str] | None = None
             ) -> ResolvedObjectMapping:
    return ResolvedObjectMapping(object_type, selected_id, values,
                                 source_ids or {key: selected_id for key in values})


def _alternate_model_xml() -> str:
    def lgm(qualifier: str, alpha: str) -> str:
        return f"""<LGM ccy='{qualifier}'>
          <CalibrationType>Bootstrap</CalibrationType>
          <Volatility><Calibrate>Y</Calibrate><VolatilityType>Hagan</VolatilityType>
            <ParamType>Piecewise</ParamType><TimeGrid>1,3</TimeGrid>
            <InitialValue>{alpha},0.03,0.04</InitialValue></Volatility>
          <Reversion><Calibrate>N</Calibrate><ReversionType>HullWhite</ReversionType>
            <ParamType>Constant</ParamType><TimeGrid/><InitialValue>0.02</InitialValue></Reversion>
          <CalibrationSwaptions><Expiries>1Y,2Y</Expiries><Terms>19Y,18Y</Terms><Strikes/></CalibrationSwaptions>
        </LGM>"""

    def fx(qualifier: str, sigma: str) -> str:
        return f"""<CrossCcyLGM foreignCcy='{qualifier}'><DomesticCcy>GBP</DomesticCcy>
          <CalibrationType>Bootstrap</CalibrationType>
          <Sigma><Calibrate>Y</Calibrate><ParamType>Piecewise</ParamType>
            <TimeGrid>1,3</TimeGrid><InitialValue>{sigma},0.15,0.2</InitialValue></Sigma>
          <CalibrationOptions><Expiries>6M,1Y</Expiries><Strikes/></CalibrationOptions>
        </CrossCcyLGM>"""

    return f"""<Simulation>
      <Parameters><Scenario>Simple</Scenario><Calendar>GBP,CHF</Calendar>
        <Grid>2,6M</Grid><Sequence>SobolBrownianBridge</Sequence>
        <Seed>19</Seed><Samples>8</Samples><Discretization>Exact</Discretization>
        <DayCounter>Actual/360</DayCounter></Parameters>
      <CrossAssetModel><DomesticCcy>GBP</DomesticCcy>
        <Currencies><Currency>GBP</Currency><Currency>CHF</Currency><Currency>JPY</Currency></Currencies>
        <BootstrapTolerance>0.0001</BootstrapTolerance><Measure>LGM</Measure>
        <InterestRateModels>{lgm('DEFAULT', '0.01')}{lgm('CHF', '0.025')}</InterestRateModels>
        <ForeignExchangeModels>{fx('DEFAULT', '0.1')}{fx('JPY', '0.3')}</ForeignExchangeModels>
        <InstantaneousCorrelations/></CrossAssetModel>
    </Simulation>"""


def _alternate_roles() -> dict[str, ResolvedMarketRole]:
    return {
        "lgmcalibration": _role("lgmcalibration", "rates", "rates", {
            "DiscountingCurves": _mapping("DiscountingCurves", "rates", {
                "GBP": "Yield/GBP/GBP-DISC",
                "CHF": "Yield/CHF/CHF-DISC",
                "JPY": "Yield/JPY/JPY-DISC",
            }),
            "SwaptionVolatilities": _mapping("SwaptionVolatilities", "swaptions", {
                "GBP": "SwaptionVolatility/GBP/GBP-CUSTOM",
                "CHF": "SwaptionVolatility/CHF/CHF-CUSTOM",
                "JPY": "SwaptionVolatility/JPY/JPY-CUSTOM",
            }),
        }),
        "fxcalibration": _role("fxcalibration", "cross", "cross", {
            "DiscountingCurves": _mapping("DiscountingCurves", "cross-curves", {
                "GBP": "Yield/GBP/GBP-CROSS",
                "CHF": "Yield/CHF/CHF-CROSS",
                "JPY": "Yield/JPY/JPY-CROSS",
            }),
            "FxSpots": _mapping("FxSpots", "spots", {
                "GBPCHF": "FX/GBP/CHF",
                "JPYGBP": "FX/JPY/GBP",
            }),
            "FxVolatilities": _mapping("FxVolatilities", "fx-vols", {
                "GBPCHF": "FXVolatility/GBP/CHF/GBPCHF",
                "JPYGBP": "FXVolatility/JPY/GBP/JPYGBP",
            }),
        }),
    }


def test_original_ccs_resolves_nine_ordered_factors_and_all_79_quote_coordinates():
    _, _, model, asof, roles = _original_ccs()

    requests = resolve_calibration_requests(model, asof=asof, market_roles=roles)

    assert requests.factor_order == (
        "IR:EUR", "IR:USD", "IR:GBP", "IR:CHF", "IR:JPY",
        "FX:USDEUR", "FX:GBPEUR", "FX:CHFEUR", "FX:JPYEUR",
    )
    assert tuple(item.factor for item in requests.requests) == requests.factor_order
    assert (requests.clock.asof, requests.clock.process_day_counter,
            requests.clock.process_calendar) == (
                date(2016, 2, 5), "Actual/Actual (ISDA)", ("EUR", "USD", "GBP", "CHF"))
    assert len(requests.requests) == 9
    assert requests.target_count == 79
    assert tuple(len(item.targets) for item in requests.requests) == (11, 11, 11, 11, 11, 6, 6, 6, 6)

    rates = requests.requests[:5]
    assert tuple((item.currency, item.configuration_qualifier, item.cloned_from) for item in rates) == (
        ("EUR", "EUR", None), ("USD", "DEFAULT", "DEFAULT"),
        ("GBP", "DEFAULT", "DEFAULT"), ("CHF", "CHF", None),
        ("JPY", "DEFAULT", "DEFAULT"),
    )
    assert rates[1].source_configuration.fields == rates[2].source_configuration.fields
    assert rates[0].surface.role == "lgmcalibration"
    assert rates[0].surface.requested_configuration == "collateral_inccy"
    assert rates[0].surface.selected_section_id == "default"
    assert rates[0].surface.object_reference == "SwaptionVolatility/EUR/EUR_SW_N"
    assert rates[0].discount_curves[0].object_reference == "Yield/EUR/EUR1D"
    assert rates[0].discount_curves[0].selected_section_id == "ois"
    assert rates[-1].surface.object_reference == "SwaptionVolatility/CHF/CHF_SW_N"
    assert rates[0].targets[0].strike_kind == "ATM"
    assert rates[0].targets[0].term.source == "19Y"
    rate_alpha = rates[0].parameters[0]
    assert (rate_alpha.name, rate_alpha.parameter_type, rate_alpha.configured_time_grid) == (
        "Volatility", "Piecewise", (1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0))
    assert tuple(item.source for item in rate_alpha.knot_expiry_candidates) == (
        "1Y", "2Y", "4Y", "6Y", "8Y", "10Y", "12Y", "14Y", "16Y", "18Y")
    assert rate_alpha.time_basis == "selected calibration discount curve"

    fx = requests.requests[5:]
    assert tuple((item.factor, item.configuration_qualifier, item.cloned_from) for item in fx) == (
        ("FX:USDEUR", "USD", None), ("FX:GBPEUR", "GBP", None),
        ("FX:CHFEUR", "DEFAULT", "DEFAULT"), ("FX:JPYEUR", "DEFAULT", "DEFAULT"),
    )
    assert fx[0].surface.role == "fxcalibration"
    assert fx[0].surface.requested_configuration == "xois_eur"
    assert fx[0].surface.object_reference == "FXVolatility/EUR/USD/EURUSD"
    assert fx[0].fx_orientation.model_pair == "USDEUR"
    assert fx[0].fx_orientation.source_spot_pair == "EURUSD"
    assert fx[0].fx_orientation.source_spot_reference.object_reference == "FX/EUR/USD"
    assert fx[0].fx_orientation.invert_spot_to_model is True
    assert tuple(item.object_reference for item in fx[0].discount_curves) == (
        "Yield/EUR/EUR1D", "Yield/USD/USD-IN-EUR")
    assert fx[0].targets[0].strike_kind == "ATMF"
    assert fx[0].targets[0].expiry_date == date(2017, 2, 5)
    assert tuple(item.source for item in fx[0].parameters[0].knot_expiry_candidates) == (
        "1Y", "2Y", "3Y", "4Y", "5Y")
    assert fx[0].parameters[0].time_basis == "selected domestic discount curve"
    assert not hasattr(fx[0].targets[0], "market_value")


def test_alternate_currency_order_keeps_complete_defaults_and_pair_orientation():
    model = parse_ore_simulation_model(_alternate_model_xml())

    requests = resolve_calibration_requests(
        model, asof=date(2024, 1, 31), market_roles=_alternate_roles())

    assert requests.factor_order == (
        "IR:GBP", "IR:CHF", "IR:JPY", "FX:CHFGBP", "FX:JPYGBP")
    assert tuple(item.factor for item in requests.requests) == requests.factor_order
    assert tuple((item.currency, item.configuration_qualifier, item.cloned_from)
                 for item in requests.requests[:3]) == (
        ("GBP", "DEFAULT", "DEFAULT"), ("CHF", "CHF", None),
        ("JPY", "DEFAULT", "DEFAULT"),
    )
    assert requests.requests[0].source_configuration.fields == requests.requests[2].source_configuration.fields
    assert requests.requests[0].source_configuration.fields != requests.requests[1].source_configuration.fields
    assert requests.requests[3].fx_orientation.source_spot_pair == "GBPCHF"
    assert requests.requests[3].fx_orientation.invert_spot_to_model is True
    assert tuple(item.object_reference for item in requests.requests[3].discount_curves) == (
        "Yield/GBP/GBP-CROSS", "Yield/CHF/CHF-CROSS")
    assert requests.requests[4].fx_orientation.source_spot_pair == "JPYGBP"
    assert requests.requests[4].fx_orientation.invert_spot_to_model is False
    assert requests.requests[3].surface.object_reference == "FXVolatility/GBP/CHF/GBPCHF"
    assert requests.requests[4].surface.object_reference == "FXVolatility/JPY/GBP/JPYGBP"
    # QuantLib period addition follows ORE's unadjusted FX option-expiry rule.
    assert requests.requests[3].targets[0].expiry_date == date(2024, 7, 31)


def test_missing_selected_quote_surface_fails_closed():
    _, _, model, asof, roles = _original_ccs()
    lgm = roles["lgmcalibration"]
    swaption = lgm.objects["SwaptionVolatilities"]
    values = dict(swaption.values)
    source_ids = dict(swaption.source_ids)
    values.pop("CHF")
    source_ids.pop("CHF")
    changed_objects = dict(lgm.objects)
    changed_objects["SwaptionVolatilities"] = replace(
        swaption, values=values, source_ids=source_ids)
    changed_roles = dict(roles)
    changed_roles["lgmcalibration"] = replace(lgm, objects=changed_objects)

    with pytest.raises(ValueError, match="object is missing for CHF"):
        resolve_calibration_requests(model, asof=asof, market_roles=changed_roles)


def test_missing_requested_fx_quote_coordinate_fails_closed():
    model = parse_ore_simulation_model(_alternate_model_xml())
    source = ET.fromstring(_alternate_model_xml())
    expiry = source.find(
        "./CrossAssetModel/ForeignExchangeModels/CrossCcyLGM[@foreignCcy='DEFAULT']"
        "/CalibrationOptions/Expiries")
    expiry.text = ""
    missing_expiry_model = parse_ore_simulation_model(ET.tostring(source))

    with pytest.raises(ValueError, match="requires a valid CalibrationOptions/Expiries"):
        resolve_calibration_requests(
            missing_expiry_model, asof=date(2024, 1, 31), market_roles=_alternate_roles())
    assert model.source_sha256 != missing_expiry_model.source_sha256


def test_fx_surface_must_be_selected_from_the_fx_calibration_role():
    model = parse_ore_simulation_model(_alternate_model_xml())
    roles = _alternate_roles()
    fx_role = roles["fxcalibration"]
    objects = dict(fx_role.objects)
    fx_vols = objects["FxVolatilities"]
    objects["FxVolatilities"] = replace(fx_vols, values={"JPYGBP": fx_vols.values["JPYGBP"]},
                                        source_ids={"JPYGBP": fx_vols.source_ids["JPYGBP"]})
    roles["fxcalibration"] = replace(fx_role, objects=objects)

    with pytest.raises(ValueError, match="no mapping for CHFGBP"):
        resolve_calibration_requests(model, asof=date(2024, 1, 31), market_roles=roles)
