from __future__ import annotations

import csv
from pathlib import Path
from xml.etree import ElementTree as ET

import QuantLib as ql
import pytest

from ingot.adapters.report_inputs.curvebuilding_portfolio import (
    DEFERRED_SWAP,
    DUPLICATE_ID,
    PRICED,
    CurveBuildingPortfolioError,
    _fra_fields,
    price_curvebuilding_fra_portfolio,
)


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
        _fra_fields(trade)


def test_original_curvebuilding_fras_match_saved_native_npv_rows():
    if not ENTRYPOINT.is_file() or not NATIVE_NPV.is_file():
        pytest.skip("pinned raw ORE inputs and saved native NPV report are unavailable")
    original_evaluation_date = ql.Settings.instance().evaluationDate
    ql.Settings.instance().evaluationDate = ql.Date(3, ql.April, 2001)
    try:
        result = price_curvebuilding_fra_portfolio(ENTRYPOINT)
        assert ql.Settings.instance().evaluationDate == ql.Date(3, ql.April, 2001)
    finally:
        ql.Settings.instance().evaluationDate = original_evaluation_date

    assert result.asof.isoformat() == "2016-02-05"
    assert result.base_currency == "EUR"
    assert result.source_trade_count == 314
    assert result.priced_trade_count == 27
    assert len(result.duplicate_trade_ids) == 11
    assert result.active_analytics == ("cashflow", "curves", "npv")
    assert result.active_output_files == {
        "cashflow": "flows.csv", "curves": "curves.csv", "npv": "npv.csv",
    }
    assert not result.complete_npv_report_available
    assert any("276 Swap rows are deferred" in blocker for blocker in result.report_blockers)
    assert any("cashflow analytic is not emitted" in blocker for blocker in result.report_blockers)

    duplicates = [row for row in result.trade_statuses if row.status == DUPLICATE_ID]
    assert len(duplicates) == 11
    assert all(row.duplicate_of_ordinal is not None
               and row.duplicate_of_ordinal < row.ordinal for row in duplicates)
    assert all(row.status == DEFERRED_SWAP
               for row in result.trade_statuses
               if row.trade_type == "Swap" and row.status != DUPLICATE_ID)
    assert all(row.status == PRICED
               for row in result.trade_statuses if row.trade_type == "ForwardRateAgreement")

    native_rows = {
        row["#TradeId"]: row for row in csv.DictReader(NATIVE_NPV.read_text().splitlines())
        if row["TradeType"] == "ForwardRateAgreement"
    }
    excerpt_rows = {
        row["#TradeId"]: row for row in csv.DictReader(result.fra_npv_excerpt.splitlines())
    }
    assert len(native_rows) == 27
    assert excerpt_rows == native_rows
    source_portfolio = ET.parse(ENTRYPOINT.parent / "portfolio_consistency_ois.xml").getroot()
    strikes = {
        trade.get("id"): float(trade.findtext("./ForwardRateAgreementData/Strike"))
        for trade in source_portfolio.findall("./Trade")
        if trade.findtext("./TradeType") == "ForwardRateAgreement"
    }
    assert max(abs(value.fixing_value - strikes[value.trade_id])
               for value in result.fra_valuations) < 1e-8
