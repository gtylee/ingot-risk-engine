"""Original ORE Exposure CCS contract structure and independent principal arithmetic."""

from tests.fixtures.test_source_roots import NATIVE_ROOT
from datetime import date
from pathlib import Path

import pytest

from ingot.adapters.product_inputs.ore_ccs import UnsupportedCCSContract, compile_exposure_ccs


ORE = NATIVE_ROOT


def _source(path: str) -> bytes:
    if not ORE.exists():
        pytest.skip("pinned ORE source checkout unavailable")
    return (ORE / path).read_bytes()


@pytest.fixture(scope="module")
def original():
    portfolio = _source("Examples/Exposure/Input/portfolio_ccs.xml")
    conventions = _source("Examples/Input/conventions.xml")
    return portfolio, conventions, compile_exposure_ccs(portfolio, conventions)


def test_original_trade_terms_and_reset_schedule(original):
    _, _, book = original
    assert [c.trade_id for c in book.contracts] == [
        "CCSwap", "XCCY_Swap_EUR_USD", "XCCY_Swap_EUR_USD_RESET"]
    assert [(len(c.coupons), len(c.principal_events)) for c in book.contracts] == [
        (105, 4), (40, 4), (40, 42)]
    plain, fixed_xccy, reset = book.contracts
    assert plain.currencies == ("EUR", "USD")
    assert fixed_xccy.currencies == ("USD", "EUR")
    assert reset.currencies == ("USD", "EUR")
    assert {(c.index, c.spread) for c in plain.coupons} == {
        ("EUR-EURIBOR-3M", 0.0), (None, 0.0)}
    assert {(c.index, c.spread) for c in fixed_xccy.coupons} == {
        ("USD-LIBOR-6M", 0.0), ("EUR-EURIBOR-6M", 0.015)}
    eur = [c for c in reset.coupons if c.currency == "EUR"]
    assert len(eur) == 20
    assert eur[0].fixed_notional == 88_312_931.57
    assert eur[0].cashflow_spec is not None
    assert eur[1].fixed_notional is None
    assert eur[1].cashflow_spec is None
    assert eur[1].reset_notional.fixing_date == date(2016, 8, 3)
    assert eur[1].reset_notional.foreign_amount == 100_000_000
    assert eur[1].reset_notional.source_fx_index == "FX-ECB-EUR-USD"
    assert eur[1].reset_notional.resolved_fx_index == "FX-ECB-USD-EUR"
    assert eur[1].spread == 0.015
    assert sum(len(c.coupons) for c in book.contracts) == 185
    assert sum(len(c.principal_events) for c in book.contracts) == 50


def test_backward_rule_ccs_schedule_is_compiled_from_source(original):
    from xml.etree import ElementTree as ET

    portfolio, conventions, _ = original
    root = ET.fromstring(portfolio)
    trade = root.find("./Trade[@id='XCCY_Swap_EUR_USD']")
    for rules in trade.findall("./SwapData/LegData/ScheduleData/Rules"):
        rules.find("./Rule").text = "Backward"
    book = compile_exposure_ccs(
        ET.tostring(root), conventions, trade_ids=("XCCY_Swap_EUR_USD",))
    contract, = book.contracts
    assert len(contract.coupons) == 40
    for leg_no in (0, 1):
        coupons = tuple(item for item in contract.coupons if item.leg_no == leg_no)
        assert all(left.accrual_start < right.accrual_start
                   for left, right in zip(coupons, coupons[1:]))


def test_hand_calculated_principal_ledger_with_synthetic_fx(original):
    _, _, book = original
    reset = book.contracts[2]
    keyed_fx = {
        (e.reset_notional.source_fx_index, e.reset_notional.fixing_date): 1.20
        for e in reset.principal_events if e.reset_notional is not None
    }
    ledger = {(trade, event): (pay, currency, amount)
              for trade, event, pay, currency, amount in book.resolve_principal(keyed_fx)}
    trade = "XCCY_Swap_EUR_USD_RESET"
    assert ledger[(trade, f"{trade}:1:1:start")] == (
        date(2016, 2, 5), "EUR", 88_312_931.57)
    assert ledger[(trade, f"{trade}:1:1:end")] == (
        date(2016, 8, 5), "EUR", -88_312_931.57)
    assert ledger[(trade, f"{trade}:1:2:start")][:2] == (
        date(2016, 8, 5), "EUR")
    assert ledger[(trade, f"{trade}:1:2:start")][2] == pytest.approx(83_333_333.33333333)
    assert ledger[(trade, f"{trade}:1:2:end")][2] == pytest.approx(-83_333_333.33333333)
    assert ledger[(trade, f"{trade}:0:1:start")][2] == -100_000_000.0
    assert ledger[(trade, f"{trade}:0:1:end")][2] == 100_000_000.0
    with pytest.raises(ValueError, match="FX-reset principal"):
        book.resolve_principal({})
    with pytest.raises(ValueError, match="FX fixing"):
        book.resolve_principal({key: float("nan") for key in keyed_fx})


@pytest.mark.parametrize("old,new", [
    (b"FX-ECB-EUR-USD", b"FX-ECB-EUR-GBP"),
    (b"<NotionalInitialExchange>true", b"<NotionalInitialExchange>false"),
    (b"<Spread>0.0</Spread>", b"<Spread>0.0</Spread><Gearings><Gearing>2</Gearing></Gearings>"),
])
def test_unsupported_source_terms_are_rejected(original, old, new):
    portfolio, conventions, _ = original
    assert old in portfolio
    with pytest.raises(UnsupportedCCSContract):
        compile_exposure_ccs(portfolio.replace(old, new, 1), conventions)


def test_valid_notional_and_counterparty_changes_are_compiled(original):
    portfolio, conventions, before = original
    changed = portfolio.replace(b"88312931.57", b"88312931.58", 1).replace(b"CPTY_A", b"CPTY_B")
    after = compile_exposure_ccs(changed, conventions)
    assert after.source_sha256 != before.source_sha256
    assert after.contracts[1].coupons[20].fixed_notional == pytest.approx(88312931.58)
    assert all(contract.counterparty == "CPTY_B" for contract in after.contracts)


def test_selected_fx_lag_inconsistent_with_reset_is_rejected(original):
    from xml.etree import ElementTree as ET
    portfolio, conventions, _ = original
    root = ET.fromstring(conventions)
    selected = next(n for n in root.findall(".//FX") if n.findtext("Id") == "FX-ECB-EUR-USD")
    selected.find("SpotDays").text = "1"
    with pytest.raises(UnsupportedCCSContract, match="FX reset terms"):
        compile_exposure_ccs(portfolio, ET.tostring(root))


@pytest.mark.parametrize("tag,index", (("IborIndex","EUR-EURIBOR-6M"),("OvernightIndex","EUR-EONIA")))
def test_explicit_index_declaration_is_not_silent(original, tag, index):
    from xml.etree import ElementTree as ET
    portfolio, conventions, _ = original
    root = ET.fromstring(conventions)
    changed = ET.SubElement(root, tag)
    ET.SubElement(changed, "Id").text = index
    ET.SubElement(changed, "FixingDays").text = "3"
    with pytest.raises(UnsupportedCCSContract, match=f"explicit {tag} overrides"):
        compile_exposure_ccs(portfolio, ET.tostring(root))


def test_ccs_zero_lag_cross_calendar_coupon_fixes_preceding(original):
    from xml.etree import ElementTree as ET
    source,conventions,_=original
    root=ET.fromstring(source)
    trade=root.find("Trade[@id='XCCY_Swap_EUR_USD']")
    for leg in trade.findall("SwapData/LegData"):
        if leg.findtext("Currency")=="USD":
            leg.find("Currency").text="GBP"
            leg.find("FloatingLegData/Index").text="GBP-LIBOR-6M"
            leg.find("FloatingLegData/FixingDays").text="0"
        for key,value in (("StartDate","20160505"),("EndDate","20220505"),("Calendar","TARGET")):
            leg.find(f"ScheduleData/Rules/{key}").text=value
    book=compile_exposure_ccs(ET.tostring(root),conventions,trade_ids=("XCCY_Swap_EUR_USD",))
    coupon=next(c for c in book.contracts[0].coupons
        if c.currency=="GBP" and c.accrual_start==date(2018,5,7))
    assert coupon.fixing_date==date(2018,5,4)
