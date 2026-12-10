
from tests.fixtures.test_source_roots import NATIVE_ROOT
import csv
import io
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import QuantLib as ql
import pytest

from ingot.adapters.report_inputs.exposure_european_swaption_report import (
    build_exposure_european_swaption_report,
)
from ingot.adapters.report_inputs.exposure_european_swaption_types import (
    ExposureEuropeanSwaptionError,
)


INPUT = NATIVE_ROOT / 'Examples/Exposure/Input'
SOURCE = INPUT / "ore_swaption.xml"


@pytest.fixture(scope="module")
def report():
    return build_exposure_european_swaption_report(SOURCE)


@pytest.mark.skipif(not SOURCE.is_file(), reason="pinned ORE source unavailable")
def test_alternate_source_report_base_fails_before_curve_assembly(tmp_path):
    root = ET.parse(SOURCE).getroot()
    parameter = root.find("./Analytics/Analytic[@type='npv']/Parameter[@name='baseCurrency']")
    assert parameter is not None
    parameter.text = "USD"
    altered = tmp_path / "ore_swaption.xml"
    ET.ElementTree(root).write(altered, encoding="utf-8", xml_declaration=True)
    with pytest.raises(ExposureEuropeanSwaptionError,
                       match="supports only EUR base currency, not 'USD'"):
        build_exposure_european_swaption_report(altered)


@pytest.mark.skipif(not SOURCE.is_file(), reason="pinned ORE source unavailable")
def test_prices_are_source_bound_to_resolved_market_and_full_normal_surface(report):
    assert report.asof.isoformat() == "2016-02-05"
    assert report.pricing_configuration == "xois_eur"
    assert report.discount_curve_reference == "Yield/EUR/EUR1D"
    assert report.projection_curve_reference == "Yield/EUR/EUR3M"
    assert report.volatility_curve_reference == "SwaptionVolatility/EUR/EUR_SW_N"
    assert report.volatility_quote_count == 154
    assert len(report.quote_key_sha256) == 64
    assert set(report.source_sha256) == {
        "oreXml", "portfolioFile", "marketConfigFile", "fixingDataFile",
        "pricingEnginesFile", "curveConfigFile", "conventionsFile", "marketDataFile",
        "calendarAdjustment",
    }
    assert len(report.prices) == 5


@pytest.mark.skipif(not SOURCE.is_file(), reason="pinned ORE source unavailable")
def test_signed_multileg_bachelier_prices_and_cash_premium(report):
    by_id = {value.trade_id: value for value in report.prices}
    cash = by_id["EuropeanSwaptionCash"]
    physical = by_id["EuropeanSwaptionPhysical"]
    assert cash.option_pv == pytest.approx(1_054_339.0922337044, abs=1e-7)
    assert physical.option_pv == pytest.approx(1_058_929.0685803446, abs=1e-7)
    assert by_id["Swaption"].option_pv == pytest.approx(-7_381_160.939170763, abs=1e-6)
    assert cash.additional_results["fixedBps"] > 0
    assert cash.additional_results["floatingBps"] < 0
    assert cash.additional_results["atmForward"] == pytest.approx(0.01567540601593385, abs=1e-14)
    assert cash.additional_results["strike"] == pytest.approx(0.02, abs=1e-14)
    assert cash.additional_results["swapLength"] == 10.0
    assert cash.additional_results["impliedVolatility"] == pytest.approx(
        cash.additional_results["stdDev"] / math.sqrt(cash.additional_results["timeToExpiry"]),
        abs=1e-15,
    )
    expected_cash = ql.bachelierBlackFormula(
        ql.Option.Put,
        cash.strike,
        cash.forward,
        cash.std_dev,
        cash.annuity,
    )
    expected_physical = ql.bachelierBlackFormula(
        ql.Option.Put,
        physical.strike,
        physical.forward,
        physical.std_dev,
        physical.annuity,
    )
    assert abs(cash.option_pv - expected_cash) <= 1e-8
    assert abs(physical.option_pv - expected_physical) <= 1e-8
    assert cash.annuity != physical.annuity

    cash_premium = by_id["EuropeanSwaptionCashPremium"]
    physical_premium = by_id["EuropeanSwaptionPhysicalPremium"]
    assert cash_premium.option_pv == cash.option_pv
    assert physical_premium.option_pv == physical.option_pv
    assert cash_premium.premium_pv == pytest.approx(-1_046_385.2082514704, abs=1e-7)
    assert physical_premium.premium_pv == cash_premium.premium_pv
    assert cash_premium.npv == pytest.approx(7_953.883982234052, abs=1e-7)
    assert physical_premium.npv == pytest.approx(12_543.860328874202, abs=1e-7)


@pytest.mark.skipif(not SOURCE.is_file(), reason="pinned ORE source unavailable")
def test_cashflow_subset_projects_every_euribor_coupon_and_reconciles_underlying(report):
    expected_counts = {
        "EuropeanSwaptionCash": 50,
        "EuropeanSwaptionPhysical": 50,
        "EuropeanSwaptionCashPremium": 51,
        "EuropeanSwaptionPhysicalPremium": 51,
        "Swaption": 105,
    }
    assert len(report.cashflows_csv.splitlines()) == 1 + sum(expected_counts.values())
    rows = list(csv.DictReader(io.StringIO(report.cashflows_csv)))
    for price in report.prices:
        rows_for_trade = [row for row in rows if row["#TradeId"] == price.trade_id]
        assert len(rows_for_trade) == expected_counts[price.trade_id]
        floating = [row for row in rows_for_trade if row["LegNo"] == "0"]
        fixed = [row for row in rows_for_trade if row["LegNo"] == "1"]
        premiums = [row for row in rows_for_trade if row["FlowType"] == "Premium"]
        assert all(row["FlowType"] == "InterestProjected" for row in floating)
        assert all(row["fixingDate"] != "#N/A" and row["fixingValue"] != "#N/A" for row in floating)
        assert all(row["FlowType"] == "Interest" for row in fixed)
        assert len(premiums) == (1 if price.premium_pv else 0)
        if premiums:
            premium = premiums[0]
            assert premium["LegNo"] == "2" and premium["CashflowNo"] == "1"
            assert premium["Currency"] == "EUR"
            assert float(premium["Amount"]) < 0.0
            assert float(premium["PresentValue"]) == pytest.approx(price.premium_pv, abs=1e-7)
            for field in (
                "Coupon", "Accrual", "AccrualStartDate", "AccrualEndDate", "AccruedAmount",
                "fixingDate", "fixingValue", "Notional", "FloorStrike", "CapStrike",
                "FloorVolatility", "CapVolatility", "EffectiveFloorVolatility",
                "EffectiveCapVolatility",
            ):
                assert premium[field] == "#N/A"
        underlying_rows = [row for row in rows_for_trade if row["LegNo"] in {"0", "1"}]
        pv_sum = sum(float(row["PresentValue"]) for row in underlying_rows)
        expected = price.underlying_npv * (1 if price.trade_id != "Swaption" else -1)
        assert pv_sum == pytest.approx(expected, abs=1e-7)


@pytest.mark.skipif(not SOURCE.is_file(), reason="pinned ORE source unavailable")
def test_report_keeps_whole_portfolio_exclusions_and_analytics_explicit(report):
    assert report.unsupported_trade_ids == (
        "ForwardSwap", "BermudanSwaptionCash", "BermudanSwaptionPhysical",
        "AmericanSwaptionCash", "AmericanSwaptionPhysical", "Swap", "ShortSwap",
        "CallableSwap",
    )
    blocked = dict(report.blocked_analytics)
    assert set(blocked) == {"curves", "calibration", "simulation", "xva"}
    assert len(report.npv_csv.splitlines()) == 6
    assert report.npv_csv.splitlines()[0].startswith("#TradeId,")
    additional = list(csv.DictReader(io.StringIO(report.additional_results_csv)))
    assert len(additional) > 200
    keys = {(row["#TradeId"], row["ResultId"]) for row in additional}
    for trade_id in (
        "EuropeanSwaptionCash", "EuropeanSwaptionPhysical",
        "EuropeanSwaptionCashPremium", "EuropeanSwaptionPhysicalPremium", "Swaption",
    ):
        assert (trade_id, "annuity") in keys
        assert (trade_id, "underlyingNpv") in keys
        assert (trade_id, "instMultiplier") in keys
    result_values = {(row["#TradeId"], row["ResultId"]): (row["ResultType"], row["ResultValue"])
                     for row in additional}
    for trade_id in (
        "EuropeanSwaptionCash", "EuropeanSwaptionPhysical", "EuropeanSwaptionCashPremium",
        "EuropeanSwaptionPhysicalPremium", "Swaption",
    ):
        assert result_values[(trade_id, "PricingConfigProductType[0]")] == (
            "string", "EuropeanSwaption",
        )
        assert result_values[(trade_id, "PricingConfigProductType[1]")] == (
            "string", "EuropeanSwaption_NonStandard",
        )
        assert result_values[(trade_id, "PricingConfigModel")] == ("string", "BlackBachelier")
        assert result_values[(trade_id, "PricingConfigEngine")] == (
            "string", "BlackBachelierSwaptionEngine",
        )


@pytest.mark.skipif(not SOURCE.is_file(), reason="pinned ORE source unavailable")
def test_report_pins_at_par_coupon_mode_and_restores_caller_quantlib_state():
    settings = ql.Settings.instance()
    caller_date = settings.evaluationDate
    caller_mode = bool(ql.IborCoupon.usingAtParCoupons())
    marker_date = ql.Date(17, ql.January, 2001)
    reports = []
    try:
        settings.evaluationDate = marker_date
        for start_at_par in (True, False):
            (ql.IborCoupon.createAtParCoupons if start_at_par
             else ql.IborCoupon.createIndexedCoupons)()
            report = build_exposure_european_swaption_report(SOURCE)
            reports.append({
                value.trade_id: (value.option_pv, value.premium_pv, value.npv)
                for value in report.prices
            })
            assert bool(ql.IborCoupon.usingAtParCoupons()) is start_at_par
            assert settings.evaluationDate == marker_date
        assert reports[0].keys() == reports[1].keys()
        for trade_id in reports[0]:
            assert reports[0][trade_id] == pytest.approx(reports[1][trade_id], abs=1e-9)
    finally:
        settings.evaluationDate = caller_date
        (ql.IborCoupon.createAtParCoupons if caller_mode
         else ql.IborCoupon.createIndexedCoupons)()


def _relocated_source(tmp_path, *, missing_curve_config=False):
    root = ET.parse(SOURCE).getroot()
    input_path = root.find("./Setup/Parameter[@name='inputPath']")
    assert input_path is not None
    input_path.text = str(INPUT)
    root.append(ET.Comment("non-economic entrypoint edit"))
    if missing_curve_config:
        curve_config = root.find("./Setup/Parameter[@name='curveConfigFile']")
        assert curve_config is not None
        curve_config.text = str(tmp_path / "missing_curve_config.xml")
    altered = tmp_path / "renamed_run.xml"
    ET.ElementTree(root).write(altered, encoding="utf-8", xml_declaration=True)
    return altered


@pytest.mark.skipif(not SOURCE.is_file(), reason="pinned ORE source unavailable")
def test_relocated_entrypoint_preserves_source_economics(tmp_path, report):
    altered = _relocated_source(tmp_path)
    relocated_report = build_exposure_european_swaption_report(altered)
    assert relocated_report.npv_csv == report.npv_csv
    assert relocated_report.cashflows_csv == report.cashflows_csv
    assert relocated_report.additional_results_csv == report.additional_results_csv
    assert relocated_report.source_sha256["oreXml"] != report.source_sha256["oreXml"]
    assert {key: value for key, value in relocated_report.source_sha256.items() if key != "oreXml"} == {
        key: value for key, value in report.source_sha256.items() if key != "oreXml"
    }


@pytest.mark.skipif(not SOURCE.is_file(), reason="pinned ORE source unavailable")
def test_missing_selected_curve_config_is_rejected_before_pricing(tmp_path):
    altered = _relocated_source(tmp_path, missing_curve_config=True)
    settings = ql.Settings.instance()
    caller_date = settings.evaluationDate
    caller_mode = bool(ql.IborCoupon.usingAtParCoupons())
    marker_date = ql.Date(17, ql.January, 2001)
    try:
        settings.evaluationDate = marker_date
        ql.IborCoupon.createIndexedCoupons()
        with pytest.raises(ExposureEuropeanSwaptionError,
                           match="curveConfigFile is missing or not a regular file"):
            build_exposure_european_swaption_report(altered)
        assert settings.evaluationDate == marker_date
        assert not ql.IborCoupon.usingAtParCoupons()
    finally:
        settings.evaluationDate = caller_date
        (ql.IborCoupon.createAtParCoupons if caller_mode
         else ql.IborCoupon.createIndexedCoupons)()
