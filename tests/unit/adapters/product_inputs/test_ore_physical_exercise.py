"""Unchanged ORE source resolves physical exercise, premiums and exclusions."""
from datetime import date
from pathlib import Path
from xml.etree import ElementTree as ET

import QuantLib as ql
import pytest

from ingot.adapters.product_inputs.ore_physical_exercise import resolve_ore_physical_exercise_trade
from ingot.conventions.daycounts import day_counter
from ingot.conventions.indices import make_index

FIXTURE = Path(__file__).resolve().parents[3] / "fixtures/ore_exposure_portfolio_swaptions.xml"
ASOF = date(2016, 2, 5)


def test_source_physical_exercise_contracts_are_ordinary_vs_callable_and_premium_signed():
    root = ET.parse(FIXTURE).getroot()
    resolved = {}
    failures = {}
    for trade in root.findall("./Trade"):
        if trade.findtext("TradeType") not in {"Swaption", "CallableSwap"}:
            continue
        try:
            value = resolve_ore_physical_exercise_trade(
                trade, asof=ASOF, calendar_resolver=lambda _: ql.TARGET(),
                day_counter_resolver=day_counter, index_resolver=make_index)
            resolved[value.trade_id] = value
        except ValueError as exc:
            failures[trade.get("id")] = str(exc)
    assert set(resolved) == {"EuropeanSwaptionPhysical", "EuropeanSwaptionPhysicalPremium",
                             "BermudanSwaptionPhysical", "Swaption", "CallableSwap"}
    assert set(failures) == {"EuropeanSwaptionCash", "EuropeanSwaptionCashPremium",
                             "BermudanSwaptionCash", "AmericanSwaptionCash", "AmericanSwaptionPhysical"}
    premium = resolved["EuropeanSwaptionPhysicalPremium"]
    assert premium.signed_premium == -1_090_000
    assert premium.premium_date == date(2026, 3, 1)
    assert premium.underlying.projection_index_id == "EUR-EURIBOR-3M"
    assert all(not item.underlying.reverse_option_legs_for_long for item in resolved.values() if not item.callable_swap)
    assert resolved["CallableSwap"].underlying.reverse_option_legs_for_long


def test_wrong_premium_currency_is_rejected():
    root = ET.parse(FIXTURE).getroot()
    trade = root.find("./Trade[@id='EuropeanSwaptionPhysicalPremium']")
    trade.find(".//PremiumCurrency").text = "USD"
    with pytest.raises(ValueError, match="underlying currency"):
        resolve_ore_physical_exercise_trade(trade, asof=ASOF,
            calendar_resolver=lambda _: ql.TARGET(), day_counter_resolver=day_counter,
            index_resolver=make_index)
