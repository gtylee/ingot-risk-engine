from datetime import date

import pytest

from ingot.reports.curves import CurveReportColumn, CurveReportValues, render_curves_csv
from ingot.reports.minimal_setup import (
    render_minimal_setup_flows, render_minimal_setup_npv,
)


def test_curve_report_renderer_emits_complete_ore_columns_only():
    report = CurveReportValues(
        (("1M", date(2026, 1, 5)), ("2M", date(2026, 2, 5))),
        (CurveReportColumn("ALT_DISC", (.99, .98)),
         CurveReportColumn("ALT_FWD", (.991, .981))),
    )
    assert render_curves_csv(report) == (
        "#Tenor,Date,ALT_DISC,ALT_FWD\n"
        "1M,2026-01-05,0.990000000000000,0.991000000000000\n"
        "2M,2026-02-05,0.980000000000000,0.981000000000000\n"
    )


def test_curve_report_renderer_refuses_a_partial_selected_market():
    report = CurveReportValues(
        (("1M", date(2026, 1, 5)),),
        (CurveReportColumn("ALT_DISC", (.99,)),
         CurveReportColumn("ALT_CREDIT", None, "credit builder unavailable")),
    )
    with pytest.raises(ValueError, match="complete curves.csv unavailable.*ALT_CREDIT"):
        render_curves_csv(report)


def test_minimal_setup_generic_report_headers_and_row_bytes():
    npv = render_minimal_setup_npv((
        "Swap_A", "Swap", "2036-03-03", "20.073770", "1335.214177", "EUR",
        "1335.214177", "EUR", "10000000.00", "EUR", "10000000.00", "NS_A", "CP_A",
    ))
    assert npv == (
        "#TradeId,TradeType,Maturity,MaturityTime,NPV,NpvCurrency,NPV(Base),BaseCurrency,"
        "Notional,NotionalCurrency,Notional(Base),NettingSet,CounterParty\n"
        "Swap_A,Swap,2036-03-03,20.073770,1335.214177,EUR,1335.214177,EUR,"
        "10000000.00,EUR,10000000.00,NS_A,CP_A\n"
    )
    flow = render_minimal_setup_flows((
        ("Swap_A", "Swap", "0", "0", "2016-08-05", "InterestProjected", "100.0000",
         "EUR", "0.0200000000", "0.5000000000", "2016-02-05", "2016-08-05",
         "0.0000", "#N/A", "#N/A", "10000000.0000", "0.9900000000",
         "99.0000000000", "1.0000000000", "99.0000000000", "EUR", "#N/A", "#N/A",
         "#N/A", "#N/A", "#N/A", "#N/A"),
    ))
    assert flow.startswith(
        "#TradeId,Type,CashflowNo,LegNo,PayDate,FlowType,Amount,Currency,Coupon,Accrual,"
        "AccrualStartDate,AccrualEndDate,AccruedAmount,fixingDate,fixingValue,Notional,"
        "DiscountFactor,PresentValue,FXRate(Local-Base),PresentValue(Base),BaseCurrency,"
        "FloorStrike,CapStrike,FloorVolatility,CapVolatility,EffectiveFloorVolatility,"
        "EffectiveCapVolatility\n"
    )
    assert flow.endswith(
        "Swap_A,Swap,0,0,2016-08-05,InterestProjected,100.0000,EUR,0.0200000000,"
        "0.5000000000,2016-02-05,2016-08-05,0.0000,#N/A,#N/A,10000000.0000,"
        "0.9900000000,99.0000000000,1.0000000000,99.0000000000,EUR,#N/A,#N/A,"
        "#N/A,#N/A,#N/A,#N/A\n"
    )
