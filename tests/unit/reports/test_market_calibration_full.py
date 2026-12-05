from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from ingot.reports.market_calibration_full import (
    MARKET_CALIBRATION_CASHFLOWS_FILENAME, CalibrationCashflow,
    MinimalCalibrationManifest, render_calibration_cashflows,
)
from ingot.reports.minimal_setup_calibration import (
    build_minimal_setup_default_calibration_reports,
    build_minimal_setup_default_yield_calibrations,
)


SOURCE = Path("/private/tmp/engine-ore-diag-bf4232/Examples/MinimalSetup/Input/todaysmarket.xml")


def _row(curve="EUR1D"):
    return CalibrationCashflow(
        curve, date(2016, 8, 5), "Deposit", "DEP/EUR/6M", 0, 0,
        date(2016, 8, 5), "Interest", 100.0, "EUR", .02, .5,
        date(2016, 2, 5), date(2016, 8, 5), 0.0,
        None, None, 10000.0, .99, 99.0, 1.0, 99.0, "EUR",
    )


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
    engine = "/private/tmp/engine-ore-diag-bf4232/Examples/MinimalSetup/Input"
    gbp = "/private/tmp/pythonore-e2dff507c/Examples/MinimalSetup/Input"
    report = build_minimal_setup_default_calibration_reports(engine, gbp)
    assert report.manifest == manifest
    assert tuple(item.curve.curve_id for item in report.yield_curves) == manifest.yield_curve_ids
    assert tuple(item.curve.curve_id for item in report.yield_curves) == (
        "EUR1D", "GBP1D", "EUR6M", "GBP6M")
    assert all(item.source_quote_ids and item.source_quote_values
               and all(abs(error) < 1e-10 for error in item.independent_residuals)
               and item.source_hashes for item in report.yield_curves)
    market_lines = report.market_calibration_csv.splitlines()
    assert len(market_lines) == 195  # 4 x (2 scalars + 14 x 3 pillars) + 18 vol fields + header
    assert market_lines[1] == "yieldCurve,EUR1D,dayCounter,,,,string,Actual/360"
    assert market_lines[45] == "yieldCurve,GBP1D,dayCounter,,,,string,Actual/365 (Fixed)"
    assert market_lines[177].startswith("fxVol,EURGBP,dayCounter")
    assert report.helper_cashflows_csv.splitlines() == [
        "#MarketObjectType,MarketObjectId,PillarDate,RateHelperType,MdLabel,CashflowNo,LegNo,PayDate,FlowType,Amount,Currency,Coupon,Accrual,AccrualStartDate,AccrualEndDate,AccruedAmount,fixingDate,fixingValue,Notional,DiscountFactor,PresentValue,FXRate(Local-Base),PresentValue(Base),BaseCurrency"]
    curves = build_minimal_setup_default_yield_calibrations(engine, gbp)
    with pytest.raises(ValueError, match="source-proven direct-zero"):
        render_calibration_cashflows((), required_curve_ids=manifest.yield_curve_ids)
    empty_rows = render_calibration_cashflows(
        (), required_curve_ids=manifest.yield_curve_ids, direct_zero_curves=curves)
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
    with pytest.raises(ValueError, match="source-proven direct-zero"):
        render_calibration_cashflows((), required_curve_ids=("EUR1D",))
