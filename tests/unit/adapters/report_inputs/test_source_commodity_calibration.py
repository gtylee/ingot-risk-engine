"""Demand boundaries for the scoped commodity calibration evidence."""
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.report_inputs.source_commodity_calibration_demand import (
    CommodityDemand, commodity_demands, commodity_reference,
)


def test_model_reference_is_actually_requested_and_scenario_vol_is_loaded_when_frozen():
    source = ET.fromstring("""
    <Simulation>
      <CrossAssetModel>
        <Commodities><Commodity>ACTIVE</Commodity></Commodities>
        <CommodityModels><CommoditySchwartz name="ACTIVE"/><CommoditySchwartz name="DORMANT"/></CommodityModels>
      </CrossAssetModel>
      <Market>
        <Commodities><Names><Name>ACTIVE</Name></Names></Commodities>
        <CommodityVolatilities><Simulate>false</Simulate><Names><Name id="FROZEN"/></Names></CommodityVolatilities>
      </Market>
    </Simulation>""")
    assert set(commodity_demands(source, market_configuration="scenario")) == {
        CommodityDemand("CommodityCurves", "default", "ACTIVE"),
        CommodityDemand("CommodityVolatilities", "default", "ACTIVE"),
        CommodityDemand("CommodityCurves", "scenario", "ACTIVE"),
        CommodityDemand("CommodityVolatilities", "scenario", "FROZEN"),
    }


def test_nondefault_commodity_mapping_is_not_guessed():
    market = ET.fromstring("""
    <TodaysMarket>
      <Configuration id="risk"><CommodityCurvesId>other</CommodityCurvesId></Configuration>
      <CommodityCurves id="default"><CommodityCurve name="KEY">Commodity/GBP/A</CommodityCurve></CommodityCurves>
      <CommodityCurves id="other"><CommodityCurve name="KEY">Commodity/GBP/B</CommodityCurve></CommodityCurves>
    </TodaysMarket>""")
    assert commodity_reference(market, CommodityDemand("CommodityCurves", "default", "KEY")) == (
        "Commodity/GBP/A")
    with pytest.raises(ValueError, match="non-default source commodity"):
        commodity_reference(market, CommodityDemand("CommodityCurves", "risk", "KEY"))
