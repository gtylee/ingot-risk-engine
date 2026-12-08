from __future__ import annotations

from tests.fixtures.test_source_roots import NATIVE_ROOT, RECORDED_EXAMPLES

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
from ingot.adapters.report_inputs.curvebuilding import inspect_curvebuilding_curves_report
from ingot.adapters.report_inputs.curvebuilding_reports import build_curvebuilding_scoped_reports
from ingot.adapters.report_inputs.curvebuilding_fra_pricing import fra_fields
from ingot.adapters.ore_swap_portfolio import parse_ore_swap_portfolio
from ingot.cashflows.schedules import compile_schedule, notional_exchange_payment_dates
from ingot.reports.ore_csv_schema import FLOW_COLUMNS


ENGINE_EXAMPLES = NATIVE_ROOT / 'Examples'
ENTRYPOINT = ENGINE_EXAMPLES / "CurveBuilding/Input/ore_consistency_ois.xml"
NATIVE_NPV = RECORDED_EXAMPLES / "CurveBuilding/ExpectedOutput/consistency/ois/npv.csv"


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


def test_generic_swap_parser_preserves_leg_fixing_days_override():
    xml = _minimal_swap_portfolio("2").replace(
        "<FixingDays>2</FixingDays>", "<FixingDays>0</FixingDays>")
    legs = parse_ore_swap_portfolio(xml)
    fixed, floating = legs
    assert fixed.terms.fixing_days is None
    assert floating.terms.fixing_days == 0


def test_generic_swap_parser_resolves_simple_initial_final_notional_exchanges():
    root = ET.fromstring(_minimal_swap_portfolio("0"))
    for leg in root.findall("./Trade/SwapData/LegData"):
        exchanges = ET.SubElement(leg.find("./Notionals"), "Exchanges")
        ET.SubElement(exchanges, "NotionalInitialExchange").text = "true"
        ET.SubElement(exchanges, "NotionalFinalExchange").text = "true"
        ET.SubElement(exchanges, "NotionalAmortizingExchange").text = "false"
        ET.SubElement(leg, "NotionalPaymentLag").text = "2"
    fixed, floating = parse_ore_swap_portfolio(ET.tostring(root, encoding="unicode"))
    assert fixed.terms.notional_initial_exchange
    assert fixed.terms.notional_final_exchange
    assert floating.terms.notional_initial_exchange
    assert floating.terms.notional_final_exchange
    assert {leg.terms.notional_payment_lag for leg in (fixed, floating)} == {2}


def test_amortizing_notional_exchange_remains_fail_closed():
    root = ET.fromstring(_minimal_swap_portfolio("0"))
    exchanges = ET.SubElement(root.find("./Trade/SwapData/LegData/Notionals"), "Exchanges")
    ET.SubElement(exchanges, "NotionalAmortizingExchange").text = "true"
    with pytest.raises(ValueError, match="NotionalAmortizingExchange"):
        parse_ore_swap_portfolio(ET.tostring(root, encoding="unicode"))


def test_fx_reset_notionals_remain_fail_closed():
    root = ET.fromstring(_minimal_swap_portfolio("0"))
    ET.SubElement(root.find("./Trade/SwapData/LegData/Notionals"), "FXReset")
    with pytest.raises(ValueError, match="FX reset or unsupported notional fields"):
        parse_ore_swap_portfolio(ET.tostring(root, encoding="unicode"))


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
    assert result.priced_trade_count == 278
    assert len(result.fra_valuations) == 27
    assert len(result.swap_valuations) == 251
    assert len(result.duplicate_trade_ids) == 11
    assert result.active_analytics == ("cashflow", "curves", "npv")
    assert result.active_output_files == {
        "cashflow": "flows.csv", "curves": "curves.csv", "npv": "npv.csv",
    }
    assert not result.complete_npv_report_available
    assert any("25 unique Swap rows are deferred" in blocker for blocker in result.report_blockers)
    assert any("cashflow analytic is not emitted" in blocker for blocker in result.report_blockers)

    duplicates = [row for row in result.trade_statuses if row.status == DUPLICATE_ID]
    assert len(duplicates) == 11
    assert all(row.duplicate_of_ordinal is not None
               and row.duplicate_of_ordinal < row.ordinal for row in duplicates)
    swaps = [row for row in result.trade_statuses
             if row.trade_type == "Swap" and row.status != DUPLICATE_ID]
    assert len(swaps) == 276
    assert sum(row.status == PRICED for row in swaps) == 251
    assert sum(row.status == DEFERRED_SWAP for row in swaps) == 25
    assert Counter(row.reason for row in swaps if row.status == DEFERRED_SWAP) == {
        "generic source Swap pricing deferred: selected pricing market has no unambiguous FX conversion path from SEK to EUR: no configured FX conversion path from SEK to EUR": 14,
        "generic source Swap pricing deferred: ORE swap leg currency does not match its configured index": 11,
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
    assert len(native_rows) == 278
    assert len(native_all) == 278
    assert excerpt_rows == native_rows == native_all
    assert not result.complete_npv_report_available
    assert all(row.report_row.trade_id == row.trade_id for row in result.swap_valuations)

    coverage = inspect_curvebuilding_curves_report(ENTRYPOINT)
    scoped = build_curvebuilding_scoped_reports(result, coverage)
    assert set(scoped.reports) == {"npv.csv", "flows.csv", "curves.csv"}
    assert set(scoped.diagnostic_reports) == {
        "todaysmarketcalibration_rates_scoped.csv",
        "todaysmarketcalibration_cashflows_rates_scoped.csv",
        "todaysmarketcalibration_coverage.json",
    }
    assert scoped.reports["npv.csv"] == result.npv_excerpt
    assert scoped.data_rows["npv.csv"] == 278
    flow_rows = list(csv.DictReader(scoped.reports["flows.csv"].splitlines()))
    assert tuple(flow_rows[0]) == FLOW_COLUMNS
    assert len(flow_rows) == scoped.data_rows["flows.csv"]
    assert {row["#TradeId"] for row in flow_rows} <= priced_ids
    assert any(row["FlowType"] == "Notional" for row in flow_rows)
    fra_flow_rows = {row["#TradeId"]: row for row in flow_rows
                     if row["Type"] == "ForwardRateAgreement"}
    assert set(fra_flow_rows) == {value.trade_id for value in result.fra_valuations}
    for value in result.fra_valuations:
        row = fra_flow_rows[value.trade_id]
        assert row["FlowType"] == "InterestProjected"
        assert row["PayDate"] == value.accrual_end.isoformat()
        assert row["fixingDate"] == value.fixing_date.isoformat()
        assert row["Amount"] == f"{value.signed_settlement_amount:.4f}"
        assert row["Coupon"] == f"{value.fixing_value - value.strike:.10f}"
        assert row["DiscountFactor"] == f"{value.discount_factor:.10f}"
    principal_rows = [row for row in flow_rows if row["FlowType"] == "Notional"]
    assert principal_rows
    assert all(int(row["LegNo"]) in {2, 3} for row in principal_rows)
    assert all(int(row["CashflowNo"]) in {1, 2} for row in principal_rows)
    curve_rows = list(csv.reader(scoped.reports["curves.csv"].splitlines()))
    assert curve_rows[0] == ["#Tenor", "Date", *coverage.computed_column_names]
    assert len(curve_rows) == 241
    assert scoped.data_rows["curves.csv"] == 240
    assert len(scoped.deferred_trade_ids) == 25
    assert len(scoped.duplicate_trade_row_ids) == 11
    assert scoped.unsupported_curve_columns == tuple(
        column.name for column in coverage.blocked_columns
    )
    assert set(scoped.unavailable_reports) == {
        "todaysmarketcalibration.csv", "todaysmarketcalibration_cashflows.csv",
    }
    assert not scoped.complete_for_raw_request

    saved_ois_dir = RECORDED_EXAMPLES / "CurveBuilding/ExpectedOutput/consistency/ois"
    assert not (saved_ois_dir / "flows.csv").exists()
    assert not (saved_ois_dir / "curves.csv").exists()
    assert not (saved_ois_dir / "todaysmarketcalibration.csv").exists()
    assert not (saved_ois_dir / "todaysmarketcalibration_cashflows.csv").exists()

    source_portfolio = ET.parse(ENTRYPOINT.parent / "portfolio_consistency_ois.xml").getroot()

    exchange_trades = [
        trade for trade in source_portfolio.findall("./Trade")
        if any(
            (flag.text or "").strip().lower() == "true"
            for flag in trade.findall("./SwapData/LegData/Notionals/Exchanges/*")
            if flag.tag in {"NotionalInitialExchange", "NotionalFinalExchange"}
        )
    ]
    assert len(exchange_trades) == 15
    exchange_xml = "<Portfolio>" + "".join(
        ET.tostring(trade, encoding="unicode") for trade in exchange_trades
    ) + "</Portfolio>"
    exchange_legs = parse_ore_swap_portfolio(exchange_xml)
    valuation_by_id = {row.trade_id: row for row in result.swap_valuations}
    for trade in exchange_trades:
        trade_id = trade.get("id")
        assert trade_id in valuation_by_id
        legs = [leg for leg in exchange_legs if leg.trade_id == trade_id]
        actual = [row for row in valuation_by_id[trade_id].coupons
                  if row.flow_type == "Notional"]
        expected = []
        for leg in legs:
            terms = leg.terms
            initial_day, final_day = notional_exchange_payment_dates(
                terms, compile_schedule(terms),
            )
            leg_sign = -1 if terms.payer else 1
            if initial_day is not None:
                expected.append((leg.leg_number, initial_day, -terms.notional * leg_sign))
            if final_day is not None:
                expected.append((leg.leg_number, final_day, terms.notional * leg_sign))
        actual_flows = sorted(
            (row.leg_number, row.payment_date, row.signed_amount) for row in actual
        )
        assert actual_flows == sorted(expected)

    strikes = {
        trade.get("id"): float(trade.findtext("./ForwardRateAgreementData/Strike"))
        for trade in source_portfolio.findall("./Trade")
        if trade.findtext("./TradeType") == "ForwardRateAgreement"
    }
    assert max(abs(value.fixing_value - strikes[value.trade_id])
               for value in result.fra_valuations) < 1e-8
