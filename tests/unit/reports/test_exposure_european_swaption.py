import csv
import io
import math
from pathlib import Path

import QuantLib as ql
import pytest

from ingot.reports.exposure_european_swaption import (
    ExposureEuropeanSwaptionError,
    build_exposure_european_swaption_report,
)


INPUT = Path("/Users/gordonlee/Documents/Engine/Examples/Exposure/Input")
SOURCE = INPUT / "ore_swaption.xml"


@pytest.fixture(scope="module")
def report():
    return build_exposure_european_swaption_report(SOURCE)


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
    }
    assert len(report.prices) == 5


@pytest.mark.skipif(not SOURCE.is_file(), reason="pinned ORE source unavailable")
def test_signed_multileg_bachelier_prices_and_cash_premium(report):
    by_id = {value.trade_id: value for value in report.prices}
    cash = by_id["EuropeanSwaptionCash"]
    physical = by_id["EuropeanSwaptionPhysical"]
    assert cash.option_pv == pytest.approx(1_054_339.0922337044, abs=1e-7)
    assert physical.option_pv == pytest.approx(1_058_929.0685803446, abs=1e-7)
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
        "EuropeanSwaptionCashPremium": 50,
        "EuropeanSwaptionPhysicalPremium": 50,
        "Swaption": 105,
    }
    assert len(report.cashflows_csv.splitlines()) == 1 + sum(expected_counts.values())
    rows = list(csv.DictReader(io.StringIO(report.cashflows_csv)))
    for price in report.prices:
        rows_for_trade = [row for row in rows if row["#TradeId"] == price.trade_id]
        assert len(rows_for_trade) == expected_counts[price.trade_id]
        floating = [row for row in rows_for_trade if row["LegNo"] == "0"]
        fixed = [row for row in rows_for_trade if row["LegNo"] == "1"]
        assert all(row["FlowType"] == "InterestProjected" for row in floating)
        assert all(row["fixingDate"] != "#N/A" and row["fixingValue"] != "#N/A" for row in floating)
        assert all(row["FlowType"] == "Interest" for row in fixed)
        pv_sum = sum(float(row["PresentValue"]) for row in rows_for_trade)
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


@pytest.mark.skipif(not SOURCE.is_file(), reason="pinned ORE source unavailable")
def test_mutated_entrypoint_is_rejected_before_pricing(tmp_path):
    altered = tmp_path / "ore_swaption.xml"
    altered.write_bytes(SOURCE.read_bytes() + b"\n<!-- local mutation -->\n")
    with pytest.raises(ExposureEuropeanSwaptionError, match="source oreXml differs"):
        build_exposure_european_swaption_report(altered)
