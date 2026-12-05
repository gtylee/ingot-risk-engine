from dataclasses import replace
from datetime import date
from hashlib import sha256
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import QuantLib as ql
import pytest

from ingot.adapters.product_inputs.raw_capfloor import read_raw_usd_capfloor_case
from ingot.products.capfloor import price_capfloor, SuppliedCapFloorMarketRoles


ORIGINAL = Path("/private/tmp/pythonore-native-coverage-20261204-final/exposure_capfloor_xva/native/Examples")
ORE = ORIGINAL / "Exposure/Input/ore_capfloor.xml"


@pytest.mark.skipif(not ORE.exists(), reason="pinned local original Exposure snapshot unavailable")
def test_original_capfloor_selectors_and_complete_selected_quote_grid():
    case = read_raw_usd_capfloor_case(ORE)
    assert case.asof == date(2016, 2, 5)
    assert (case.pricing_market, case.vol_curve_id, case.vol_type, case.index,
            case.discount_curve_id) == ("xois_eur", "USD_CF_N", "Normal",
                                       "USD-LIBOR-3M", "Yield/USD/USD1D")
    assert (case.pricing_discount_curve_id, case.projection_curve_id,
            case.vol_mapping_id, case.input_type, case.settlement_days,
            case.interpolation_method) == (
            "Yield/USD/USD-IN-EUR", "Yield/USD/USD3M", "default (implicit)",
            "TermVolatilities (implicit)", 0, "BicubicSpline (implicit)")
    assert len(case.expiries) == 12 and len(case.strikes) == 19
    assert case.selected_quote_count == 228
    assert len(case.source_paths) == len(case.source_sha256) == 6
    assert case.source_sha256 == tuple(sha256(p.read_bytes()).hexdigest()
                                       for p in case.source_paths)
    assert [(t.trade_id, t.option_type, t.position, t.cap_strike, t.floor_strike)
            for t in case.trades] == [
            ("cap_01", "cap", -1, .03, None),
            ("floor_01", "floor", 1, None, .005),
            ("collar_02", "collar", 1, .03, .005)]
    trade = case.trades[0]
    assert (trade.currency, trade.index_name, trade.tenor, trade.fixing_days) == (
        "USD", "USD-LIBOR-3M", "3M", 2)
    assert trade.calendar.name() == "US settlement"
    assert trade.index_calendar.name() == "London stock exchange"


@pytest.mark.skipif(not ORE.exists(), reason="pinned local original Exposure snapshot unavailable")
def test_original_selector_mutation_fails_closed(tmp_path):
    folder = tmp_path / "Input"
    folder.mkdir()
    shutil.copy(ORE, folder / "ore_capfloor.xml")
    tree = ET.parse(folder / "ore_capfloor.xml")
    tree.getroot().find("./Markets/Parameter[@name='pricing']").text = "default"
    tree.write(folder / "ore_capfloor.xml")
    with pytest.raises(ValueError, match="pricing market selector"):
        read_raw_usd_capfloor_case(folder / "ore_capfloor.xml")


def _copied_case(tmp_path):
    exposure = tmp_path / "Examples/Exposure/Input"
    shared = tmp_path / "Examples/Input"
    exposure.mkdir(parents=True)
    shared.mkdir(parents=True)
    root = ET.parse(ORE).getroot()
    setup = {x.get("name"): x.text.strip() for x in root.findall("./Setup/Parameter")}
    shutil.copy(ORE, exposure / "ore_capfloor.xml")
    shutil.copy(ORE.parent / setup["portfolioFile"], exposure / setup["portfolioFile"])
    for field in ("curveConfigFile", "marketConfigFile", "marketDataFile", "pricingEnginesFile"):
        name = Path(setup[field]).name
        shutil.copy(ORIGINAL / "Input" / name, shared / name)
    return exposure / "ore_capfloor.xml", exposure, shared


@pytest.mark.skipif(not ORE.exists(), reason="pinned local original Exposure snapshot unavailable")
@pytest.mark.parametrize("file,locator,value,expected", [
    ("marketConfigFile", "./DiscountingCurves[@id='xois_eur']/DiscountingCurve[@currency='USD']",
     "Yield/USD/USD1D", "trade discount mapping"),
    ("marketConfigFile", "./IndexForwardingCurves[@id='default']/Index[@name='USD-LIBOR-3M']",
     "Yield/USD/USD1D", "projection mapping"),
    ("marketConfigFile", "./CapFloorVolatilities[@id='default']/CapFloorVolatility[@currency='USD']",
     "CapFloorVolatility/USD/OTHER", "volatility mapping"),
    ("curveConfigFile", ".//CapFloorVolatility[CurveId='USD_CF_N']/InputType",
     "CapletVolatilities", "InputType"),
])
def test_original_selected_market_mutations_fail_closed(tmp_path, file, locator, value, expected):
    ore, _, shared = _copied_case(tmp_path)
    setup = {x.get("name"): x.text.strip() for x in ET.parse(ore).getroot().findall("./Setup/Parameter")}
    path = shared / Path(setup[file]).name
    tree = ET.parse(path)
    node = tree.getroot().find(locator)
    if node is None and file == "curveConfigFile":
        node = ET.SubElement(next(x for x in tree.getroot().findall(".//CapFloorVolatility")
                                  if x.findtext("CurveId") == "USD_CF_N"), "InputType")
    assert node is not None
    node.text = value
    tree.write(path)
    with pytest.raises(ValueError, match=expected):
        read_raw_usd_capfloor_case(ore)


@pytest.mark.skipif(not ORE.exists(), reason="pinned local original Exposure snapshot unavailable")
def test_original_paths_and_duplicate_schedule_rule_fail_closed(tmp_path):
    ore, exposure, _ = _copied_case(tmp_path)
    tree = ET.parse(ore)
    tree.getroot().find("./Setup/Parameter[@name='inputPath']").text = "../Input"
    tree.write(ore)
    with pytest.raises(ValueError, match="inputPath"):
        read_raw_usd_capfloor_case(ore)
    shutil.copy(ORE, ore)
    portfolio = next(x for x in exposure.iterdir() if x.name != "ore_capfloor.xml")
    tree = ET.parse(portfolio)
    rules = tree.getroot().find("./Trade/CapFloorData/LegData/ScheduleData/Rules")
    ET.SubElement(rules, "Rule").text = "Forward"
    tree.write(portfolio)
    with pytest.raises(ValueError, match="duplicate cap/floor schedule"):
        read_raw_usd_capfloor_case(ore)


@pytest.mark.skipif(not ORE.exists(), reason="pinned local original Exposure snapshot unavailable")
@pytest.mark.parametrize("tag,value", [
    ("InterpolateOn", "OptionletVolatilities"),
    ("TimeInterpolation", "BackwardFlat"),
    ("StrikeInterpolation", "Cubic"),
    ("QuoteIncludesIndexName", "true"),
    ("VolatilityType", "Normal"),
])
def test_selected_vol_config_extra_or_duplicate_field_rejected(tmp_path, tag, value):
    ore, _, shared = _copied_case(tmp_path)
    setup = {x.get("name"): x.text.strip() for x in ET.parse(ore).getroot().findall("./Setup/Parameter")}
    path = shared / Path(setup["curveConfigFile"]).name
    tree = ET.parse(path)
    vol = next(x for x in tree.getroot().findall(".//CapFloorVolatility")
               if x.findtext("CurveId") == "USD_CF_N")
    ET.SubElement(vol, tag).text = value
    tree.write(path)
    with pytest.raises(ValueError, match="volatility configuration"):
        read_raw_usd_capfloor_case(ore)


@pytest.mark.skipif(not ORE.exists(), reason="pinned local original Exposure snapshot unavailable")
@pytest.mark.parametrize("extra", ["Rules", "Dates"])
def test_second_schedule_block_or_dates_rejected(tmp_path, extra):
    ore, exposure, _ = _copied_case(tmp_path)
    portfolio = next(x for x in exposure.iterdir() if x.name != "ore_capfloor.xml")
    tree = ET.parse(portfolio)
    schedule = tree.getroot().find("./Trade/CapFloorData/LegData/ScheduleData")
    ET.SubElement(schedule, extra)
    tree.write(portfolio)
    with pytest.raises(ValueError, match="cap/floor ScheduleData"):
        read_raw_usd_capfloor_case(ore)


def _synthetic_market(asof):
    q = ql.Date(asof.day, asof.month, asof.year)
    discount = ql.YieldTermStructureHandle(ql.FlatForward(q, .02, ql.Actual365Fixed()))
    forward = ql.YieldTermStructureHandle(ql.FlatForward(q, .025, ql.Actual365Fixed()))
    vol = ql.OptionletVolatilityStructureHandle(ql.ConstantOptionletVolatility(
        q, ql.UnitedStates(ql.UnitedStates.Settlement), ql.Following,
        .01, ql.Actual365Fixed(), ql.Normal))
    return discount, forward, vol


ROLES = SuppliedCapFloorMarketRoles("synthetic:flat-pricing-discount",
    "synthetic:flat-projection", "synthetic:constant-normal-optionlet",
    "unbuilt:source-stripping-discount", "derived_test_only")


def _derived_trade(kind, position):
    # This is a future-start derivative of the original contract shape, not
    # the original 2014-start Exposure portfolio or its calibrated market.
    if not ORE.exists():
        pytest.skip("pinned local original Exposure snapshot unavailable")
    case = read_raw_usd_capfloor_case(ORE)
    selected = next(t for t in case.trades if t.option_type == kind)
    return replace(selected, position=position,
                   start=date(2027, 9, 23), end=date(2029, 9, 23))


def test_derived_ql_cap_floor_collar_parity_and_position_sign():
    asof = date(2026, 2, 5)
    discount, forward, vol = _synthetic_market(asof)
    values = {}
    for kind in ("cap", "floor", "collar"):
        trade = _derived_trade(kind, 1)
        values[kind] = price_capfloor(trade, asof=asof,
            discount_curve=discount, forwarding_curve=forward,
            optionlet_volatility=vol, historical_fixings={}, market_roles=ROLES)
        assert values[kind].source == "caller_supplied_ql_market"
        assert values[kind].market_roles == ROLES
    assert values["collar"].signed_npv == pytest.approx(
        values["cap"].signed_npv - values["floor"].signed_npv, abs=1e-8)
    short = price_capfloor(_derived_trade("cap", -1), asof=asof,
        discount_curve=discount, forwarding_curve=forward,
        optionlet_volatility=vol, historical_fixings={}, market_roles=ROLES)
    assert short.signed_npv == pytest.approx(-values["cap"].signed_npv, abs=1e-12)


def test_supplied_market_reference_and_future_fixing_fail_closed():
    trade = _derived_trade("cap", 1)
    discount, forward, vol = _synthetic_market(date(2026, 2, 5))
    with pytest.raises(ValueError, match="references"):
        price_capfloor(trade, asof=date(2026, 2, 6),
            discount_curve=discount, forwarding_curve=forward,
            optionlet_volatility=vol, historical_fixings={}, market_roles=ROLES)
    with pytest.raises(ValueError, match="historical_fixings"):
        price_capfloor(trade, asof=date(2026, 2, 5),
            discount_curve=discount, forwarding_curve=forward,
            optionlet_volatility=vol, historical_fixings={date(2026, 2, 6): .01},
            market_roles=ROLES)


@pytest.mark.skipif(not ORE.exists(), reason="pinned local original Exposure snapshot unavailable")
def test_original_missing_fixing_rejected_even_with_hostile_global_history():
    trade = read_raw_usd_capfloor_case(ORE).trades[0]
    asof = date(2016, 2, 5)
    discount, forward, vol = _synthetic_market(asof)
    index = ql.USDLibor(ql.Period("3M"), forward)
    old_date = ql.Settings.instance().evaluationDate
    old_today = ql.Settings.instance().enforcesTodaysHistoricFixings
    ql.Settings.instance().evaluationDate = ql.Date(5, 2, 2016)
    ql.Settings.instance().enforcesTodaysHistoricFixings = False
    index.addFixing(ql.Date(21, 12, 2015), .012, True)
    try:
        with pytest.raises(ValueError, match="2015-12-21"):
            price_capfloor(trade, asof=asof, discount_curve=discount,
                forwarding_curve=forward, optionlet_volatility=vol,
                historical_fixings={}, market_roles=ROLES)
        with pytest.raises(ValueError, match="pre-existing USD-LIBOR"):
            price_capfloor(trade, asof=asof, discount_curve=discount,
                forwarding_curve=forward, optionlet_volatility=vol,
                historical_fixings={date(2015, 12, 21): .012}, market_roles=ROLES)
        assert ql.Settings.instance().enforcesTodaysHistoricFixings is False
        assert index.hasHistoricalFixing(ql.Date(21, 12, 2015))
    finally:
        index.clearFixings()
        ql.Settings.instance().evaluationDate = old_date
        ql.Settings.instance().enforcesTodaysHistoricFixings = old_today


@pytest.mark.skipif(not ORE.exists(), reason="pinned local original Exposure snapshot unavailable")
def test_original_contracts_with_explicit_fixing_and_synthetic_market():
    case = read_raw_usd_capfloor_case(ORE)
    discount, forward, vol = _synthetic_market(case.asof)
    results = [price_capfloor(trade, asof=case.asof,
               discount_curve=discount, forwarding_curve=forward,
               optionlet_volatility=vol,
               historical_fixings={date(2015, 12, 21): .012}, market_roles=ROLES)
               for trade in case.trades]
    assert [x.signed_npv for x in results] == pytest.approx(
        [-58624.19088498072, 22648.712510596328, 35975.478374384365], abs=1e-7)
    assert results[2].signed_npv == pytest.approx(
        -results[0].signed_npv - results[1].signed_npv, abs=1e-8)


def test_today_fixing_requires_explicit_value_and_restores_setting():
    trade = _derived_trade("cap", 1)
    asof = date(2027, 9, 21)
    discount, forward, vol = _synthetic_market(asof)
    old = ql.Settings.instance().enforcesTodaysHistoricFixings
    ql.Settings.instance().enforcesTodaysHistoricFixings = False
    try:
        with pytest.raises(ValueError, match="2027-09-21"):
            price_capfloor(trade, asof=asof, discount_curve=discount,
                forwarding_curve=forward, optionlet_volatility=vol,
                historical_fixings={}, market_roles=ROLES)
        with pytest.raises(ValueError, match="today fixing policy"):
            price_capfloor(trade, asof=asof, discount_curve=discount,
                forwarding_curve=forward, optionlet_volatility=vol,
                historical_fixings={}, market_roles=ROLES,
                today_fixing_policy="forecast")
        assert ql.Settings.instance().enforcesTodaysHistoricFixings is False
    finally:
        ql.Settings.instance().enforcesTodaysHistoricFixings = old
