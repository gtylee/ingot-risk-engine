from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

import QuantLib as ql
import pytest

from ingot.adapters.report_inputs.curvebuilding_portfolio import (
    DEFERRED_SWAP,
    DUPLICATE_ID,
    PRICED,
    CurveBuildingPortfolioError,
    price_curvebuilding_portfolio,
)
from ingot.adapters.report_inputs.curvebuilding_fra_pricing import fra_fields
from ingot.adapters.ore_swap_portfolio import parse_ore_swap_portfolio


ENGINE_EXAMPLES = Path("/private/tmp/engine-ore-diag-bf4232/Examples")
ENTRYPOINT = ENGINE_EXAMPLES / "CurveBuilding/Input/ore_consistency_ois.xml"
NATIVE_NPV = ENGINE_EXAMPLES / "CurveBuilding/ExpectedOutput/consistency/ois/npv.csv"


def test_fra_parser_fails_closed_on_unpriced_fields():
    trade = ET.fromstring("""
        <Trade id="FRA">
          <ForwardRateAgreementData>
            <StartDate>2016-03-09</StartDate><EndDate>2016-09-09</EndDate>
            <Currency>CHF</Currency><Index>CHF-LIBOR-6M</Index>
            <LongShort>Long</LongShort><Strike>-0.008</Strike><Notional>1000000</Notional>
            <Settlement>Cash</Settlement>
          </ForwardRateAgreementData>
        </Trade>
    """)
    with pytest.raises(CurveBuildingPortfolioError, match="unsupported, missing, or duplicated"):
        fra_fields(trade)


def _minimal_swap_portfolio(payment_lag: str) -> str:
    portfolio = ET.fromstring("""
        <Portfolio><Trade id="Swap"><TradeType>Swap</TradeType><SwapData>
          <LegData><LegType>Fixed</LegType><Payer>true</Payer><Currency>EUR</Currency>
            <Notionals><Notional>1000000</Notional></Notionals><DayCounter>Actual/360</DayCounter>
            <PaymentConvention>MF</PaymentConvention><ScheduleData><Rules>
              <StartDate>2016-02-05</StartDate><EndDate>2018-02-05</EndDate><Tenor>6M</Tenor>
              <Calendar>TARGET</Calendar><Convention>MF</Convention><TermConvention>MF</TermConvention>
            </Rules></ScheduleData><FixedLegData><Rates><Rate>0.01</Rate></Rates></FixedLegData>
          </LegData>
          <LegData><LegType>Floating</LegType><Payer>false</Payer><Currency>EUR</Currency>
            <Notionals><Notional>1000000</Notional></Notionals><DayCounter>Actual/360</DayCounter>
            <PaymentConvention>MF</PaymentConvention><ScheduleData><Rules>
              <StartDate>2016-02-05</StartDate><EndDate>2018-02-05</EndDate><Tenor>6M</Tenor>
              <Calendar>TARGET</Calendar><Convention>MF</Convention><TermConvention>MF</TermConvention>
            </Rules></ScheduleData><FloatingLegData><Index>EUR-EURIBOR-6M</Index>
              <FixingDays>2</FixingDays><Spreads><Spread>0</Spread></Spreads>
            </FloatingLegData>
          </LegData>
        </SwapData></Trade></Portfolio>
    """)
    for leg in portfolio.findall("./Trade/SwapData/LegData"):
        ET.SubElement(leg, "PaymentLag").text = payment_lag
        ET.SubElement(leg, "PaymentCalendar").text = "ZUB,UK"
    return ET.tostring(portfolio, encoding="unicode")


def test_generic_swap_parser_uses_the_ore_forward_schedule_default():
    legs = parse_ore_swap_portfolio(_minimal_swap_portfolio("2"))
    assert len(legs) == 2
    assert {leg.terms.rule for leg in legs} == {"Forward"}
    assert {leg.terms.payment_lag for leg in legs} == {2}
    assert {leg.terms.payment_calendar for leg in legs} == {"ZUB,UK"}


def test_ore_period_payment_lags_convert_only_days_and_weeks():
    week_lag = parse_ore_swap_portfolio(_minimal_swap_portfolio("1W"))
    assert {leg.terms.payment_lag for leg in week_lag} == {7}
    with pytest.raises(ValueError, match="unsupported ORE PaymentLag"):
        parse_ore_swap_portfolio(_minimal_swap_portfolio("1M"))


def test_original_curvebuilding_supported_swaps_and_fras_match_saved_npv_rows():
    if not ENTRYPOINT.is_file() or not NATIVE_NPV.is_file():
        pytest.skip("pinned raw ORE inputs and saved native NPV report are unavailable")
    original_evaluation_date = ql.Settings.instance().evaluationDate
    ql.Settings.instance().evaluationDate = ql.Date(3, ql.April, 2001)
    try:
        result = price_curvebuilding_portfolio(ENTRYPOINT)
        assert ql.Settings.instance().evaluationDate == ql.Date(3, ql.April, 2001)
    finally:
        ql.Settings.instance().evaluationDate = original_evaluation_date

    assert result.asof.isoformat() == "2016-02-05"
    assert result.base_currency == "EUR"
    assert result.source_trade_count == 314
    assert result.priced_trade_count == 108
    assert len(result.fra_valuations) == 27
    assert len(result.swap_valuations) == 81
    assert len(result.duplicate_trade_ids) == 11
    assert result.active_analytics == ("cashflow", "curves", "npv")
    assert result.active_output_files == {
        "cashflow": "flows.csv", "curves": "curves.csv", "npv": "npv.csv",
    }
    assert not result.complete_npv_report_available
    assert any("195 unique Swap rows are deferred" in blocker for blocker in result.report_blockers)
    assert any("cashflow analytic is not emitted" in blocker for blocker in result.report_blockers)

    duplicates = [row for row in result.trade_statuses if row.status == DUPLICATE_ID]
    assert len(duplicates) == 11
    assert all(row.duplicate_of_ordinal is not None
               and row.duplicate_of_ordinal < row.ordinal for row in duplicates)
    swaps = [row for row in result.trade_statuses
             if row.trade_type == "Swap" and row.status != DUPLICATE_ID]
    assert len(swaps) == 276
    assert sum(row.status == PRICED for row in swaps) == 81
    assert sum(row.status == DEFERRED_SWAP for row in swaps) == 195
    assert Counter(row.reason for row in swaps if row.status == DEFERRED_SWAP) == {
        "generic source Swap pricing deferred: fixing lag differs from named index convention": 50,
        "generic source Swap pricing deferred: historical EONIA evaluator is not configured for 'GBP-SONIA'": 29,
        "generic source Swap pricing deferred: unsupported named IBOR index": 28,
        "generic source Swap pricing deferred: unsupported index 'CHF-TOIS'": 28,
        "generic source Swap pricing deferred: unsupported ORE trade term: notional exchanges or FX reset": 15,
        "generic source Swap pricing deferred: unsupported index 'SEK-STIBOR-6M'": 14,
        "generic source Swap pricing deferred: unsupported index 'JPY-TONAR'": 20,
        "generic source Swap pricing deferred: unsupported day count 'ACT/ACT'": 11,
    }
    assert all(row.status == PRICED
               for row in result.trade_statuses if row.trade_type == "ForwardRateAgreement")

    native_all = {
        row["#TradeId"]: row for row in csv.DictReader(NATIVE_NPV.read_text().splitlines())
    }
    priced_ids = {row.trade_id for row in result.fra_valuations}
    priced_ids.update(row.trade_id for row in result.swap_valuations)
    native_rows = {trade_id: native_all[trade_id] for trade_id in priced_ids}
    excerpt_rows = {
        row["#TradeId"]: row for row in csv.DictReader(result.npv_excerpt.splitlines())
    }
    assert len(native_rows) == 108
    assert excerpt_rows == native_rows
    assert not result.complete_npv_report_available
    assert all(row.report_row.trade_id == row.trade_id for row in result.swap_valuations)
    source_portfolio = ET.parse(ENTRYPOINT.parent / "portfolio_consistency_ois.xml").getroot()
    strikes = {
        trade.get("id"): float(trade.findtext("./ForwardRateAgreementData/Strike"))
        for trade in source_portfolio.findall("./Trade")
        if trade.findtext("./TradeType") == "ForwardRateAgreement"
    }
    assert max(abs(value.fixing_value - strikes[value.trade_id])
               for value in result.fra_valuations) < 1e-8
