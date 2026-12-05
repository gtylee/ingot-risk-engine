from dataclasses import replace
from datetime import date
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import QuantLib as ql
import pytest

from ingot.products.raw_capfloor import (price_raw_usd_capfloor,
                                         read_raw_usd_capfloor_case)


ORIGINAL = Path("/private/tmp/pythonore-native-coverage-20261204-final/exposure_capfloor_xva/native/Examples")
ORE = ORIGINAL / "Exposure/Input/ore_capfloor.xml"


@pytest.mark.skipif(not ORE.exists(), reason="pinned local original Exposure snapshot unavailable")
def test_original_capfloor_selectors_and_complete_selected_quote_grid():
    case = read_raw_usd_capfloor_case(ORE)
    assert case.asof == date(2016, 2, 5)
    assert (case.pricing_market, case.vol_curve_id, case.vol_type, case.index,
            case.discount_curve_id) == ("xois_eur", "USD_CF_N", "Normal",
                                       "USD-LIBOR-3M", "Yield/USD/USD1D")
    assert len(case.expiries) == 12 and len(case.strikes) == 19
    assert case.selected_quote_count == 228
    assert [(t.trade_id, t.option_type, t.position, t.cap_strike, t.floor_strike)
            for t in case.trades] == [
            ("cap_01", "cap", -1, .03, None),
            ("floor_01", "floor", 1, None, .005),
            ("collar_02", "collar", 1, .03, .005)]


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


def _synthetic_market(asof):
    q = ql.Date(asof.day, asof.month, asof.year)
    discount = ql.YieldTermStructureHandle(ql.FlatForward(q, .02, ql.Actual365Fixed()))
    forward = ql.YieldTermStructureHandle(ql.FlatForward(q, .025, ql.Actual365Fixed()))
    vol = ql.OptionletVolatilityStructureHandle(ql.ConstantOptionletVolatility(
        q, ql.UnitedStates(ql.UnitedStates.Settlement), ql.Following,
        .01, ql.Actual365Fixed(), ql.Normal))
    return discount, forward, vol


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
        values[kind] = price_raw_usd_capfloor(trade, asof=asof,
            discount_curve=discount, forwarding_curve=forward,
            optionlet_volatility=vol, historical_fixings={})
        assert values[kind].source == "caller_supplied_ql_market"
    assert values["collar"].signed_npv == pytest.approx(
        values["cap"].signed_npv - values["floor"].signed_npv, abs=1e-8)
    short = price_raw_usd_capfloor(_derived_trade("cap", -1), asof=asof,
        discount_curve=discount, forwarding_curve=forward,
        optionlet_volatility=vol, historical_fixings={})
    assert short.signed_npv == pytest.approx(-values["cap"].signed_npv, abs=1e-12)


def test_supplied_market_reference_and_future_fixing_fail_closed():
    trade = _derived_trade("cap", 1)
    discount, forward, vol = _synthetic_market(date(2026, 2, 5))
    with pytest.raises(ValueError, match="references"):
        price_raw_usd_capfloor(trade, asof=date(2026, 2, 6),
            discount_curve=discount, forwarding_curve=forward,
            optionlet_volatility=vol, historical_fixings={})
    with pytest.raises(ValueError, match="historical_fixings"):
        price_raw_usd_capfloor(trade, asof=date(2026, 2, 5),
            discount_curve=discount, forwarding_curve=forward,
            optionlet_volatility=vol, historical_fixings={date(2026, 2, 6): .01})
