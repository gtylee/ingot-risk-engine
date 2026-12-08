
from tests.fixtures.test_source_roots import NATIVE_ROOT, PYTHONORE_ROOT
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest
import QuantLib as ql

from ingot.reports.market_calibration_full import (
    MARKET_CALIBRATION_CASHFLOWS_FILENAME, CalibrationCashflow,
    render_calibration_cashflows,
)
from ingot.adapters.report_inputs.minimal_setup_calibration import (
    build_minimal_setup_default_calibration_reports,
    build_minimal_setup_default_yield_calibrations,
)
from ingot.adapters.minimal_setup_request import resolve_minimal_setup_request
from ingot.adapters.report_inputs.minimal_setup_calibration_manifest import MinimalCalibrationManifest


SOURCE = NATIVE_ROOT / 'Examples/MinimalSetup/Input/todaysmarket.xml'


def _row(curve="EUR1D"):
    return CalibrationCashflow(
        curve, date(2016, 8, 5), "Deposit", "DEP/EUR/6M", 0, 0,
        date(2016, 8, 5), "Interest", 100.0, "EUR", .02, .5,
        date(2016, 2, 5), date(2016, 8, 5), 0.0,
        None, None, 10000.0, .99, 99.0, 1.0, 99.0, "EUR",
    )


def _fixing_at_asof(index, fixing_date):
    settings = ql.Settings.instance()
    previous = settings.evaluationDate
    try:
        settings.evaluationDate = ql.Date(5, ql.February, 2016)
        return index.fixing(fixing_date)
    finally:
        settings.evaluationDate = previous


def test_raw_minimal_setup_manifest_and_complete_report_from_actual_inputs():
    manifest = MinimalCalibrationManifest.from_raw_todaysmarket(SOURCE.read_bytes())
    assert manifest.yield_curve_ids == ("EUR1D", "GBP1D", "EUR6M", "GBP6M")
    assert manifest.fx_vol_ids == ("EURGBP",)
    assert manifest.ir_vol_ids == (
        "SwaptionVolatility/EUR/EUR_SWPTN", "SwaptionVolatility/GBP/GBP_SWPTN")
    with pytest.raises(ValueError, match="FX volatility"):
        manifest.require_complete(
            yield_metadata={key: object() for key in manifest.yield_curve_ids},
            fx_vol_metadata={},
            ir_vol_metadata={key: object() for key in manifest.ir_vol_ids},
            helper_cashflows={key: object() for key in manifest.yield_curve_ids},
        )
    engine = str(NATIVE_ROOT / 'Examples/MinimalSetup/Input')
    gbp = str(PYTHONORE_ROOT / 'Examples/MinimalSetup/Input')
    evaluation_date = ql.Settings.instance().evaluationDate
    report = build_minimal_setup_default_calibration_reports(engine, gbp)
    request = resolve_minimal_setup_request(
        Path(engine) / "ore.xml", working_directory=Path(engine).parent)
    resolved_report = build_minimal_setup_default_calibration_reports(request)
    assert ql.Settings.instance().evaluationDate == evaluation_date
    assert resolved_report.market_calibration_csv == report.market_calibration_csv
    assert resolved_report.helper_cashflows_csv == report.helper_cashflows_csv
    assert report.manifest == manifest
    assert tuple(item.curve.curve_id for item in report.yield_curves) == manifest.yield_curve_ids
    assert tuple(item.curve.curve_id for item in report.yield_curves) == (
        "EUR1D", "GBP1D", "EUR6M", "GBP6M")
    assert all(item.source_quote_ids and item.source_quote_values
               and all(abs(error) < 1e-10 for error in item.independent_residuals)
               and item.source_hashes for item in report.yield_curves)
    market_lines = report.market_calibration_csv.splitlines()
    assert len(market_lines) == 223  # 204 yield rows + 18 volatility rows + header
    assert market_lines[1] == "yieldCurve,EUR1D,dayCounter,,,,string,Actual/360"
    assert market_lines[45] == "yieldCurve,GBP1D,dayCounter,,,,string,Actual/365 (Fixed)"
    assert market_lines[89] == "yieldCurve,EUR6M,dayCounter,,,,string,Actual/360"
    assert market_lines[147] == "yieldCurve,GBP6M,dayCounter,,,,string,Actual/365 (Fixed)"
    assert market_lines[205].startswith("fxVol,EURGBP,dayCounter")
    index_curves = {item.curve.curve_id: item.curve for item in report.yield_curves
                    if item.curve.forward_rates is not None}
    assert tuple(index_curves) == ("EUR6M", "GBP6M")
    assert index_curves["EUR6M"].forward_index == "EUR-EURIBOR-6M"
    assert index_curves["GBP6M"].forward_index == "GBP-LIBOR-3M"
    assert all(len(curve.forward_rates) == 14 for curve in index_curves.values())
    # Native ORE adjusts an unadjusted report pillar to the index's preceding
    # fixing date before asking the selected IborIndex for its fixing.
    for curve_id, index, first_forward_row in (
            ("EUR6M", ql.Euribor6M(
                ql.YieldTermStructureHandle(
                    report.yield_curves[2].source.market.forwarding_curves["EUR-EURIBOR-6M"])), 94),
            ("GBP6M", ql.GBPLibor(
                ql.Period(3, ql.Months),
                ql.YieldTermStructureHandle(
                    report.yield_curves[3].source.gbp6m)), 152)):
        curve = index_curves[curve_id]
        rows = [line for line in market_lines if line.startswith(f"yieldCurve,{curve_id},forwardRate,")]
        assert len(rows) == 14
        assert market_lines[first_forward_row].startswith(f"yieldCurve,{curve_id},forwardRate,")
        for pillar, actual in zip(curve.pillar_dates, curve.forward_rates):
            qpillar = ql.Date(pillar.day, pillar.month, pillar.year)
            fixing_date = index.fixingCalendar().adjust(qpillar, ql.Preceding)
            if pillar == date(2016, 11, 5):
                assert fixing_date == ql.Date(4, ql.November, 2016)
            expected = _fixing_at_asof(index, fixing_date)
            assert actual == pytest.approx(expected, abs=1e-14)
            row = f"yieldCurve,{curve_id},forwardRate,{pillar.isoformat()},,,double,{expected:.8f}"
            assert row in rows
        assert any(pillar.isoformat() == "2016-11-05" for pillar in curve.pillar_dates)
    with pytest.raises(ValueError, match="source-bound index forward rates"):
        replace(report.yield_curves[2], curve=replace(
            report.yield_curves[2].curve,
            forward_rates=(.01,) * len(report.yield_curves[2].curve.pillar_dates)))
    assert report.helper_cashflows_csv.splitlines() == [
        "#MarketObjectType,MarketObjectId,PillarDate,RateHelperType,MdLabel,CashflowNo,LegNo,PayDate,FlowType,Amount,Currency,Coupon,Accrual,AccrualStartDate,AccrualEndDate,AccruedAmount,fixingDate,fixingValue,Notional,DiscountFactor,PresentValue,FXRate(Local-Base),PresentValue(Base),BaseCurrency"]
    curves = build_minimal_setup_default_yield_calibrations(engine, gbp)
    with pytest.raises(ValueError, match="complete computed"):
        render_calibration_cashflows((), required_curve_ids=manifest.yield_curve_ids)
    empty_rows = render_calibration_cashflows(
        (), required_curve_ids=manifest.yield_curve_ids,
        empty_curve_ids=tuple(item.curve.curve_id for item in curves if item.recipe == "direct-zero"))
    assert empty_rows == report.helper_cashflows_csv
    yield_map = {item.curve.curve_id: item for item in curves}
    fx_map = {item.market_object_id: item for item in report.volatility_objects
              if item.market_object_type == "fxVol"}
    ir_map = {item.market_object_id: item for item in report.volatility_objects
              if item.market_object_type == "irVol"}
    manifest.require_complete(yield_metadata=yield_map, fx_vol_metadata=fx_map,
                              ir_vol_metadata=ir_map,
                              helper_cashflows={key: () for key in manifest.yield_curve_ids})
    with pytest.raises(ValueError, match="source-bound computed yield"):
        manifest.require_complete(yield_metadata={key: object() for key in manifest.yield_curve_ids},
                                  fx_vol_metadata=fx_map, ir_vol_metadata=ir_map,
                                  helper_cashflows={key: () for key in manifest.yield_curve_ids})


def test_native_helper_cashflow_columns_types_precision_and_missing_values():
    assert MARKET_CALIBRATION_CASHFLOWS_FILENAME == "todaysmarketcalibration_cashflows.csv"
    lines = render_calibration_cashflows((_row(),), required_curve_ids=("EUR1D",)).splitlines()
    assert lines[0] == (
        "#MarketObjectType,MarketObjectId,PillarDate,RateHelperType,MdLabel,"
        "CashflowNo,LegNo,PayDate,FlowType,Amount,Currency,Coupon,Accrual,"
        "AccrualStartDate,AccrualEndDate,AccruedAmount,fixingDate,fixingValue,"
        "Notional,DiscountFactor,PresentValue,FXRate(Local-Base),"
        "PresentValue(Base),BaseCurrency")
    assert lines[1] == (
        "yieldCurve,EUR1D,2016-08-05,Deposit,DEP/EUR/6M,0,0,2016-08-05,"
        "Interest,100.0000000000,EUR,0.0200000000,0.5000000000,2016-02-05,"
        "2016-08-05,0.0000000000,#N/A,#N/A,10000.0000,0.9900000000,"
        "99.0000000000,1.0000000000,99.0000000000,EUR")


def test_helper_rows_fail_closed_on_missing_curves_or_uncomputed_values():
    with pytest.raises(ValueError, match="complete computed"):
        render_calibration_cashflows((_row(),), required_curve_ids=("EUR1D", "GBP1D"))
    with pytest.raises(ValueError, match="report currency"):
        replace(_row(), currency_code="unknown")
    with pytest.raises(ValueError, match="finite"):
        replace(_row(), amount=float("nan"))
    with pytest.raises(ValueError, match="complete computed"):
        render_calibration_cashflows((), required_curve_ids=("EUR1D",))
