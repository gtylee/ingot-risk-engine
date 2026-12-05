"""Pinned ORE selector fallback and per-role dependency checks."""
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.ore_market_selection import (MarketSelectionError,
    resolve_market_roles, resolve_pricing_configuration)


ENGINE = Path("/Users/gordonlee/Documents/Engine/Examples")


def _original(case):
    path = ENGINE / case
    if not path.is_file():
        pytest.skip("pinned original ORE example unavailable")
    root = ET.parse(path).getroot()
    config = (path.parent / root.find("./Setup/Parameter[@name='marketConfigFile']").text).resolve()
    return root, config


def test_original_exposure_selectors_keep_discount_roles_distinct():
    root, file = _original("Exposure/Input/ore_fx.xml")
    roles = resolve_market_roles(root, file)
    lgm, pricing = roles["lgmcalibration"], roles["pricing"]
    assert (lgm.requested_configuration, lgm.selected_configuration) == (
        "collateral_inccy", "collateral_inccy")
    assert lgm.objects["DiscountingCurves"].selected_id == "ois"
    assert pricing.objects["DiscountingCurves"].selected_id == "xois_eur"
    assert lgm.objects["DiscountingCurves"].values["USD"] == "Yield/USD/USD1D"
    assert pricing.objects["DiscountingCurves"].values["USD"] == "Yield/USD/USD-IN-EUR"
    assert lgm.objects["IndexForwardingCurves"].selected_id == "default"
    assert pricing.objects["IndexForwardingCurves"].values["EUR-EURIBOR-6M"] == "Yield/EUR/EUR6M"


def test_original_missing_libor_and_ois_configs_fall_back_per_role():
    root, file = _original("MinimalSetup/Input/ore.xml")
    roles = resolve_market_roles(root, file)
    assert roles["lgmcalibration"].requested_configuration == "libor"
    assert roles["lgmcalibration"].selected_configuration == "default"
    assert roles["pricing"].objects["DiscountingCurves"].values["EUR"] == "Yield/EUR/EUR1D"
    assert roles["pricing"].objects["IndexForwardingCurves"].values["EUR-EURIBOR-6M"] == "Yield/EUR/EUR6M"
    root, file = _original("CurveBuilding/Input/ore_consistency_ois.xml")
    roles = resolve_market_roles(root, file)
    assert roles["lgmcalibration"].selected_configuration == "default"
    assert roles["pricing"].selected_configuration == "collateral_inccy"
    assert roles["pricing"].objects["DiscountingCurves"].values["USD"] == "Yield/USD/USD1D"
    root, file = _original("CurveBuilding/Input/ore_discountratio_eur.xml")
    assert resolve_market_roles(root, file)["eqcalibration"].selected_configuration == "default"


def test_explicit_selected_key_overrides_default_but_missing_key_falls_back(tmp_path):
    file = tmp_path / "todaysmarket.xml"
    file.write_text("""<TodaysMarket>
      <Configuration id='default'><DiscountingCurvesId>default</DiscountingCurvesId></Configuration>
      <Configuration id='collateral'><DiscountingCurvesId>special</DiscountingCurvesId></Configuration>
      <DiscountingCurves id='default'><DiscountingCurve currency='EUR'>Yield/EUR/EUR1D</DiscountingCurve>
      <DiscountingCurve currency='USD'>Yield/USD/USD1D</DiscountingCurve></DiscountingCurves>
      <DiscountingCurves id='special'><DiscountingCurve currency='USD'>Yield/USD/USD-IN-EUR</DiscountingCurve></DiscountingCurves>
      </TodaysMarket>""")
    resolved = resolve_pricing_configuration(file, "collateral").objects["DiscountingCurves"]
    assert resolved.values == {"EUR": "Yield/EUR/EUR1D", "USD": "Yield/USD/USD-IN-EUR"}
    assert resolved.source_ids == {"EUR": "default", "USD": "special"}
    assert resolve_pricing_configuration(file, "unknown").selected_configuration == "default"


def test_duplicate_configuration_or_object_mapping_fails_closed(tmp_path):
    file = tmp_path / "todaysmarket.xml"
    file.write_text("<TodaysMarket><Configuration id='default'/><Configuration id='default'/></TodaysMarket>")
    with pytest.raises(MarketSelectionError, match="duplicate Configuration"):
        resolve_pricing_configuration(file, "default")
    file.write_text("""<TodaysMarket><Configuration id='default'/>
      <DiscountingCurves id='default'><DiscountingCurve currency='EUR'>Yield/EUR/EUR1D</DiscountingCurve>
      <DiscountingCurve currency='EUR'>Yield/EUR/EUR6M</DiscountingCurve></DiscountingCurves></TodaysMarket>""")
    with pytest.raises(MarketSelectionError, match="duplicate DiscountingCurves key"):
        resolve_pricing_configuration(file, "default")
