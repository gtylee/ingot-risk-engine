from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from ingot.reports.market_calibration_full import (
    MARKET_CALIBRATION_CASHFLOWS_FILENAME, CalibrationCashflow,
    MinimalCalibrationManifest, render_calibration_cashflows,
)
from ingot.reports.market_calibration_vols import build_minimal_setup_volatility_calibration_objects


SOURCE = Path("/private/tmp/engine-ore-diag-bf4232/Examples/MinimalSetup/Input/todaysmarket.xml")


def _row(curve="EUR1D"):
    return CalibrationCashflow(
        curve, date(2016, 8, 5), "Deposit", "DEP/EUR/6M", 0, 0,
        date(2016, 8, 5), "Interest", 100.0, "EUR", .02, .5,
        date(2016, 2, 5), date(2016, 8, 5), 0.0,
        None, None, 10000.0, .99, 99.0, 1.0, 99.0, "EUR",
    )


def test_raw_minimal_setup_manifest_has_all_selected_market_object_ids():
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
    objects = build_minimal_setup_volatility_calibration_objects(
        "/private/tmp/engine-ore-diag-bf4232/Examples/MinimalSetup/Input",
        "/private/tmp/pythonore-e2dff507c/Examples/MinimalSetup/Input")
    fx = {obj.market_object_id: obj for obj in objects if obj.market_object_type == "fxVol"}
    ir = {obj.market_object_id: obj for obj in objects if obj.market_object_type == "irVol"}
    with pytest.raises(ValueError, match="full default report still requires complete yield"):
        manifest.require_complete(
            yield_metadata={key: object() for key in manifest.yield_curve_ids},
            fx_vol_metadata=fx,
            ir_vol_metadata=ir,
            helper_cashflows={key: object() for key in manifest.yield_curve_ids},
        )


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
    empty = render_calibration_cashflows(
        (), required_curve_ids=("EUR1D", "GBP1D", "EUR6M", "GBP6M"),
        no_helper_curve_ids=("EUR1D", "GBP1D", "EUR6M", "GBP6M"))
    assert len(empty.splitlines()) == 1
    with pytest.raises(ValueError, match="complete computed"):
        render_calibration_cashflows((_row(),), required_curve_ids=("EUR1D",),
                                     no_helper_curve_ids=("EUR1D",))
