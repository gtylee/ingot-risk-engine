"""Pinned ORE selector fallback and per-role dependency checks."""

from tests.fixtures.test_source_roots import NATIVE_ROOT
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.ore_market_selection import (resolve_market_roles,
                                                 resolve_pricing_configuration)
from ingot.errors import MarketSelectionError


ENGINE = NATIVE_ROOT / 'Examples'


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


def test_renamed_market_source_and_alternate_currency_role(tmp_path):
    source = tmp_path / "source.xml"
    source.write_text("""<TodaysMarket>
      <Configuration id='default'><DiscountingCurvesId>base</DiscountingCurvesId></Configuration>
      <Configuration id='cleared'><DiscountingCurvesId>cleared-rates</DiscountingCurvesId></Configuration>
      <DiscountingCurves id='base'><DiscountingCurve currency='GBP'>Yield/GBP/GBP-SONIA</DiscountingCurve></DiscountingCurves>
      <DiscountingCurves id='cleared-rates'><DiscountingCurve currency='GBP'>Yield/GBP/GBP-SONIA-CSA</DiscountingCurve></DiscountingCurves>
      </TodaysMarket>""")
    renamed = tmp_path / "renamed-market-definition.xml"
    source.rename(renamed)
    root = ET.fromstring("""<ORE><Markets>
      <Parameter name='pricing'>cleared</Parameter>
      </Markets></ORE>""")
    role = resolve_market_roles(root, renamed)["pricing"]
    assert role.selected_configuration == "cleared"
    assert role.objects["DiscountingCurves"].values == {
        "GBP": "Yield/GBP/GBP-SONIA-CSA"}


def test_market_source_must_be_a_regular_non_symlink_file(tmp_path):
    target = tmp_path / "actual.xml"
    target.write_text("<TodaysMarket/>")
    link = tmp_path / "alias.xml"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(MarketSelectionError, match="regular raw file"):
        resolve_pricing_configuration(link, "default")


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


def test_fallback_uses_default_configured_section_not_literal_default(tmp_path):
    file = tmp_path / "todaysmarket.xml"
    file.write_text("""<TodaysMarket>
      <Configuration id='default'><DiscountingCurvesId>ois</DiscountingCurvesId></Configuration>
      <Configuration id='collateral'><DiscountingCurvesId>special</DiscountingCurvesId></Configuration>
      <DiscountingCurves id='default'><DiscountingCurve currency='GBP'>Yield/GBP/WRONG</DiscountingCurve></DiscountingCurves>
      <DiscountingCurves id='ois'><DiscountingCurve currency='EUR'>Yield/EUR/EUR1D</DiscountingCurve></DiscountingCurves>
      <DiscountingCurves id='special'><DiscountingCurve currency='USD'>Yield/USD/USD1D</DiscountingCurve></DiscountingCurves>
      </TodaysMarket>""")
    resolved = resolve_pricing_configuration(file, "collateral").objects["DiscountingCurves"]
    assert resolved.values == {"EUR": "Yield/EUR/EUR1D", "USD": "Yield/USD/USD1D"}
    assert resolved.source_ids == {"EUR": "ois", "USD": "special"}
    fallback = resolve_pricing_configuration(file, "unknown").objects["DiscountingCurves"]
    assert fallback.selected_id == "ois"
    assert fallback.values == {"EUR": "Yield/EUR/EUR1D"}
    assert fallback.source_ids == {"EUR": "ois"}


@pytest.mark.parametrize("section,entry1,entry2", [
    ("DiscountingCurves", "<DiscountingCurve currency='EUR'>Yield/EUR/A</DiscountingCurve>",
     "<DiscountingCurve currency='eur'>Yield/EUR/B</DiscountingCurve>"),
    ("FxSpots", "<FxSpot pair='EURUSD'>FX/EUR/USD</FxSpot>",
     "<FxSpot pair='eurusd'>FX/EUR/USD2</FxSpot>"),
])
def test_canonical_currency_and_fx_pair_collisions_fail(tmp_path, section, entry1, entry2):
    file = tmp_path / "todaysmarket.xml"
    file.write_text(f"<TodaysMarket><{section} id='default'>{entry1}{entry2}</{section}></TodaysMarket>")
    with pytest.raises(MarketSelectionError, match=f"duplicate {section} key"):
        resolve_pricing_configuration(file, "default")


def test_selected_default_case_collision_is_not_silent_override(tmp_path):
    file = tmp_path / "todaysmarket.xml"
    file.write_text("""<TodaysMarket>
      <Configuration id='default'><DiscountingCurvesId>ois</DiscountingCurvesId></Configuration>
      <Configuration id='chosen'><DiscountingCurvesId>special</DiscountingCurvesId></Configuration>
      <DiscountingCurves id='ois'><DiscountingCurve currency='EUR'>Yield/EUR/A</DiscountingCurve></DiscountingCurves>
      <DiscountingCurves id='special'><DiscountingCurve currency='eur'>Yield/EUR/B</DiscountingCurve></DiscountingCurves>
      </TodaysMarket>""")
    with pytest.raises(MarketSelectionError, match="ambiguous DiscountingCurves key"):
        resolve_pricing_configuration(file, "chosen")


def test_index_and_yield_name_overlap_in_same_section_id_fails(tmp_path):
    file = tmp_path / "todaysmarket.xml"
    file.write_text("""<TodaysMarket>
      <IndexForwardingCurves id='default'><Index name='EUR-EURIBOR-6M'>Yield/EUR/EUR6M</Index></IndexForwardingCurves>
      <YieldCurves id='default'><YieldCurve name='eur-euribor-6m'>Yield/EUR/OTHER</YieldCurve></YieldCurves>
      </TodaysMarket>""")
    with pytest.raises(MarketSelectionError, match="name overlap"):
        resolve_pricing_configuration(file, "default")


def test_nested_swap_index_selector_retains_explicit_discounting(tmp_path):
    file=tmp_path/"todaysmarket.xml"
    source="""<TodaysMarket>
       <Configuration id="default"><SwapIndexCurvesId>cms-a</SwapIndexCurvesId></Configuration>
       <Configuration id="other"><SwapIndexCurvesId>cms-b</SwapIndexCurvesId></Configuration>
       <SwapIndexCurves id="cms-a"><SwapIndex name="CAD-CMS-1Y"><Discounting>CAD-CORRA</Discounting></SwapIndex></SwapIndexCurves>
       <SwapIndexCurves id="cms-b"><SwapIndex name="CAD-CMS-30Y"><Discounting>CAD-CDOR-3M</Discounting></SwapIndex></SwapIndexCurves>
       </TodaysMarket>"""
    file.write_text(source)
    selected=resolve_pricing_configuration(file,"other").objects["SwapIndexCurves"]
    assert selected.selected_id=="cms-b"
    assert dict(selected.values)=={"CAD-CMS-1Y":"CAD-CORRA","CAD-CMS-30Y":"CAD-CDOR-3M"}
    file.write_text(source.replace("<Discounting>CAD-CORRA</Discounting>","<Unexpected>CAD-CORRA</Unexpected>"))
    with pytest.raises(MarketSelectionError,match="unsupported SwapIndexCurves discounting binding"):
        resolve_pricing_configuration(file,"other")
