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


def _cash_contract(trade):
    from ingot.adapters.product_inputs.ore_physical_exercise import resolve_ore_cash_exercise_trade
    return resolve_ore_cash_exercise_trade(trade, asof=ASOF,
        calendar_resolver=lambda _: ql.TARGET(),
        day_counter_resolver=day_counter, index_resolver=make_index)


def test_cash_european_source_defaults_and_premium_and_explicit_collateralized_price():
    root = ET.parse(FIXTURE).getroot()
    trade = root.find("./Trade[@id='EuropeanSwaptionCashPremium']")
    contract = _cash_contract(trade)
    assert contract.terms.settlement_method.value == "ParYieldCurve"
    assert contract.signed_premium == -1_090_000
    assert contract.terms.notice_dates == contract.terms.option_payment_dates == (date(2026, 3, 1),)
    ET.SubElement(trade.find(".//OptionData"), "SettlementMethod").text = "CollateralizedCashPrice"
    assert _cash_contract(trade).terms.settlement_method.value == "CollateralizedCashPrice"
    trade.find(".//LongShort").text = "Short"
    reversed_contract = _cash_contract(trade)
    assert not reversed_contract.long and reversed_contract.signed_premium == 1_090_000


@pytest.mark.parametrize("field,value,error", [
    ("Style", "American", "American exercise requires"),
    ("NoticePeriod", "2D", "immediate exercise settlement"),
    ("MidCouponExercise", "true", "broken coupons"),
    ("PremiumPayDate", "2026-03-02", "premium after"),
    ("PayOffAtExpiry", "true", "expiry-following"),
    ("SettlementMethod", "PhysicalOTC", "settlement method"),
])
def test_cash_european_source_rejects_unrepresented_settlement(field,value,error):
    trade = ET.parse(FIXTURE).getroot().find("./Trade[@id='EuropeanSwaptionCashPremium']")
    option = trade.find(".//OptionData")
    node = option.find(field)
    if node is None:
        node = ET.SubElement(option, field)
    node.text = value
    with pytest.raises(ValueError, match=error):
        _cash_contract(trade)


def test_cash_bermudan_resolves_same_immediate_notices_as_physical_and_rejects_delayed_premium():
    trade = ET.parse(FIXTURE).getroot().find("./Trade[@id='BermudanSwaptionCash']")
    case = _cash_contract(trade)
    assert case.terms.style.value == "Bermudan"
    assert len(case.terms.notice_dates) == 5
    assert case.terms.notice_dates == case.terms.option_payment_dates
    option = trade.find(".//OptionData")
    for field,value in (("PremiumAmount","1000"),("PremiumCurrency","EUR"),
                        ("PremiumPayDate","2026-03-01")):
        ET.SubElement(option,field).text = value
    with pytest.raises(ValueError, match="premium after"):
        _cash_contract(trade)


def test_valid_american_cash_terms_are_outside_european_bermudan_slice():
    trade = ET.parse(FIXTURE).getroot().find("./Trade[@id='AmericanSwaptionCash']")
    with pytest.raises(ValueError, match="European/Bermudan"):
        _cash_contract(trade)


def test_american_endpoints_and_native_settlement_conventions():
    from ingot.adapters.product_inputs.ore_physical_exercise import resolve_ore_american_exercise_trade

    root = ET.parse(FIXTURE).getroot()
    for settlement in ("Cash", "Physical"):
        trade = root.find(f"./Trade[@id='AmericanSwaption{settlement}']")
        contract = resolve_ore_american_exercise_trade(trade, asof=ASOF,
            calendar_resolver=lambda _: ql.TARGET(), day_counter_resolver=day_counter,
            index_resolver=make_index)
        assert contract.terms.notice_dates == (date(2026, 2, 25), date(2030, 2, 25))
        assert contract.terms.mid_coupon_exercise
        assert contract.terms.settlement.value == settlement
        assert contract.terms.option_payment_dates == contract.terms.notice_dates
        assert not contract.callable_swap
        ET.SubElement(trade.find(".//OptionData"), "NoticePeriod").text = "2D"
        with pytest.raises(ValueError, match="zero notice"):
            resolve_ore_american_exercise_trade(trade, asof=ASOF,
                calendar_resolver=lambda _: ql.TARGET(), day_counter_resolver=day_counter,
                index_resolver=make_index)


def test_native_bermudan_rebate_mapping_uses_source_dated_percentage_and_notice_calendar():
    from ingot.adapters.product_inputs.ore_bermudan_observation_terms import native_bermudan_rollback_terms
    trade=ET.parse(FIXTURE).getroot().find("./Trade[@id='BermudanSwaptionPhysical']")
    option=trade.find("./SwaptionData/OptionData")
    for row in option.findall("./ExerciseDates/ExerciseDate"):
        row.text=row.text[:4]+"-04-15"
    for field,value in (("MidCouponExercise","true"),("NoticePeriod","2D"),("NoticeCalendar","TARGET"),
                        ("NoticeConvention","MF"),("ExerciseFeeSettlementPeriod","3D"),
                        ("ExerciseFeeSettlementCalendar","TARGET"),("ExerciseFeeSettlementConvention","MF")):
        ET.SubElement(option,field).text=value
    fees=ET.SubElement(option,"ExerciseFees")
    ET.SubElement(fees,"ExerciseFee",type="Percentage").text="0.002"
    ET.SubElement(fees,"ExerciseFee",type="Percentage",startDate="2028-01-01").text="0.001"
    item=resolve_ore_physical_exercise_trade(trade,asof=ASOF,calendar_resolver=lambda _:ql.TARGET(),
        day_counter_resolver=day_counter,index_resolver=make_index)
    terms=native_bermudan_rollback_terms(item,calendar_resolver=lambda _:ql.TARGET())
    assert terms["notice_days"]==2 and terms["mid_coupon"]
    assert item.terms.notice_dates[0]==date(2026,4,13)
    assert tuple(day for day,_ in terms["rebates"])==item.terms.fee_payment_dates
    assert tuple(amount for _,amount in terms["rebates"])==(-20000.,-20000.,-10000.,-10000.,-10000.)
    assert terms["rebates"][0][0]==date(2026,4,20)


def test_historical_cash_requires_explicit_route_and_uses_recorded_date_for_lag():
    from ingot.adapters.product_inputs.ore_bermudan_observation_terms import historical_bermudan_payments
    from ingot.adapters.product_inputs.ore_physical_exercise import resolve_ore_cash_exercise_trade

    trade = ET.parse(FIXTURE).getroot().find("./Trade[@id='BermudanSwaptionCash']")
    option = trade.find(".//OptionData")
    option.find("LongShort").text = "Short"
    option.find("ExerciseDates/ExerciseDate").text = "2016-02-10"
    option.append(ET.fromstring("<ExerciseData><Date>2016-02-04</Date><Price>125000</Price></ExerciseData>"))
    option.append(ET.fromstring(
        "<PaymentData><Rules><Lag>10</Lag><Calendar>TARGET</Calendar>"
        "<Convention>Following</Convention><RelativeTo>Exercise</RelativeTo></Rules></PaymentData>"))
    for node, value in (("PremiumAmount", "250"), ("PremiumCurrency", "EUR"),
                        ("PremiumPayDate", "2016-02-12")):
        ET.SubElement(option, node).text = value
    args = dict(asof=ASOF, calendar_resolver=lambda _: ql.TARGET(),
                day_counter_resolver=day_counter, index_resolver=make_index)
    with pytest.raises(ValueError, match="unsupported by this valuation route"):
        resolve_ore_cash_exercise_trade(trade, **args)
    item = resolve_ore_cash_exercise_trade(trade, **args, allow_historical=True)
    assert item.terms.historical_exercise.matched_exercise_date == date(2016, 2, 10)
    assert historical_bermudan_payments(item, calendar_resolver=lambda _: ql.TARGET()) == (
        ("cash", date(2016, 2, 18), -125000.),
        ("premium", date(2016, 2, 12), 250.),
    )
    option.find("./ExerciseData/Date").text = "2016-02-08"
    with pytest.raises(ValueError, match="historical whole-coupon Bermudan"):
        resolve_ore_cash_exercise_trade(trade, **args, allow_historical=True)
    option.find("./ExerciseData/Date").text = "2016-02-04"
    option.find("./ExerciseData").remove(option.find("./ExerciseData/Price"))
    with pytest.raises(ValueError, match="requires a recorded settlement amount"):
        resolve_ore_cash_exercise_trade(trade, **args, allow_historical=True)
