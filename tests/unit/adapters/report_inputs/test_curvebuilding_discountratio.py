from __future__ import annotations

from tests.fixtures.test_source_roots import NATIVE_ROOT

import csv
from collections import Counter
from datetime import date
from math import isfinite
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.report_inputs.curvebuilding_discountratio import (
    build_curvebuilding_discountratio_example,
)
from ingot.adapters.report_inputs.curvebuilding_contracts import ORE_SOURCE_COMMIT
from ingot.reports.market_calibration import MARKET_CALIBRATION_COLUMNS
from ingot.reports.market_calibration_full import MARKET_CALIBRATION_CASHFLOW_COLUMNS


_EXAMPLES = next((path for path in (
    NATIVE_ROOT / 'Examples',
    NATIVE_ROOT / 'Examples',
) if path.is_dir()), None)
_CURVE_IDS = {
    "EUR1D", "EUR3M", "GBP1D", "GBP3M", "GBP6M", "EUR-IN-USD",
    "GBP-IN-USD", "GBP-IN-EUR", "USD1D", "USD3M",
}
_HELPER_COUNTS = {
    "EUR1D": 32,
    "EUR3M": 27,
    "GBP1D": 29,
    "GBP3M": 19,
    "GBP6M": 26,
    "EUR-IN-USD": 15,
    "GBP-IN-USD": 12,
    "GBP-IN-EUR": 0,
    "USD1D": 20,
    "USD3M": 22,
}
_REQUIRED_HASHES = {
    "ore.xml", "curveConfigFile", "marketConfigFile", "conventionsFile",
    "marketDataFile", "fixingDataFile",
    "pricingEnginesFile", "portfolioFile", "sharedBuilderCurveConfigFile",
}


def _stage_raw_case(tmp_path: Path) -> Path:
    if _EXAMPLES is None:
        pytest.skip("pinned raw ORE source checkout is unavailable")
    source = _EXAMPLES / "CurveBuilding" / "Input" / "ore_discountratio_eur.xml"
    source_root = _EXAMPLES.resolve()
    target_root = (tmp_path / "Examples").resolve()
    target = target_root / "CurveBuilding" / "Input" / source.name
    target.parent.mkdir(parents=True)
    root = ET.fromstring(source.read_bytes())
    setup = root.find("./Setup")
    assert setup is not None
    raw_parameters = {
        "curveConfigFile", "conventionsFile", "marketDataFile", "marketConfigFile",
        "fixingDataFile", "pricingEnginesFile", "portfolioFile",
    }
    for parameter in setup.findall("./Parameter"):
        if parameter.get("name") not in raw_parameters:
            continue
        value = (parameter.text or "").strip()
        source_path = (source.parent / value).resolve()
        try:
            relative = source_path.relative_to(source_root)
        except ValueError:
            continue
        target_path = target_root / relative
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, target_path)
        if parameter.get("name") == "marketDataFile":
            shared_curve = source_path.parent / "curveconfig.xml"
            shutil.copyfile(shared_curve, target_root / "Input" / "curveconfig.xml")
    shutil.copyfile(source, target)
    return target


@pytest.fixture(scope="module")
def example():
    if _EXAMPLES is None:
        pytest.skip("pinned raw ORE source checkout is unavailable")
    return build_curvebuilding_discountratio_example(
        _EXAMPLES / "CurveBuilding" / "Input" / "ore_discountratio_eur.xml"
    )


def test_original_discount_ratio_example_closes_all_selected_curves(example):
    coverage = example.coverage
    selected_ids = {column.reference.split("/")[-1] for column in coverage.columns}

    assert example.source_commit == ORE_SOURCE_COMMIT
    assert coverage.case_id == "ore_discountratio_eur.xml"
    assert coverage.selected_market_configuration == "default"
    binding, = example.ratio_bindings
    assert binding.curve_id == "GBP-IN-EUR"
    assert tuple((c.role, c.reference) for c in binding.coordinates) == (
        ("base", "Yield/EUR/EUR1D"),
        ("numerator", "Yield/GBP/GBP-IN-USD"),
        ("denominator", "Yield/EUR/EUR-IN-USD"),
    )
    assert all(c.reference_date == date(2016, 2, 5)
               and c.day_counter == "Actual/365 (Fixed)"
               and c.knot_times and c.knot_times[0] == 0.0
               for c in binding.coordinates)
    assert coverage.request.configuration == "default"
    assert coverage.request.output_file_name == "curves.csv"
    assert coverage.request.output_todays_market_calibration
    assert coverage.request.todays_market_calibration_precision == 8
    assert len(coverage.grid) == 240
    assert coverage.grid[0] == ("1M", date(2016, 3, 7))
    assert coverage.grid[-1] == ("20Y", date(2036, 2, 5))
    assert len(coverage.columns) == 10
    assert selected_ids == _CURVE_IDS
    assert all(column.computed and len(column.values) == 240 for column in coverage.columns)
    assert not coverage.blocked_columns
    assert example.complete
    assert coverage.complete_original_request_available
    assert example.unsupported_outputs == ()
    assert example.market_calibration_cashflows_report is not None
    assert len(example.computed_helper_cashflows) == 10_471
    report_rows = list(csv.reader(example.market_calibration_cashflows_report.splitlines()))
    assert tuple((report_rows[0][0].removeprefix("#"), *report_rows[0][1:])) == (
        *MARKET_CALIBRATION_CASHFLOW_COLUMNS,
    )
    assert len(report_rows) == 10_472
    resettable_rows = tuple(row for row in example.computed_helper_cashflows
                            if row.rate_helper_type == "XCCY Resettable Swap")
    assert len(resettable_rows) == 2_998
    assert len({row.md_label for row in resettable_rows}) == 11
    assert {row.market_object_id for row in resettable_rows} == {"EUR-IN-USD"}
    assert all(row.base_currency == "USD" for row in resettable_rows)
    ordinary_rows = tuple(row for row in example.computed_helper_cashflows
                          if row.rate_helper_type != "XCCY Resettable Swap")
    assert Counter(row.rate_helper_type for row in ordinary_rows) == {
        "Deposit": 57,
        "FX Forward": 8,
        "FRA": 114,
        "OIS": 1_136,
        "Swap": 2_640,
        "Tenor Basis Swap": 1_974,
        "XCCY Swap": 1_544,
    }
    assert len({(row.market_object_id, row.md_label) for row in ordinary_rows}) == 191
    expected_currencies = {
        "GBP1D": "GBP", "GBP3M": "GBP", "GBP6M": "GBP",
        "EUR1D": "EUR", "EUR3M": "EUR", "USD1D": "USD", "USD3M": "USD",
    }
    domestic_rows = tuple(row for row in ordinary_rows
                          if row.market_object_id in expected_currencies)
    assert len(domestic_rows) == 5_921
    assert {row.market_object_id for row in domestic_rows} == set(expected_currencies)
    assert all(row.base_currency == expected_currencies[row.market_object_id]
               and row.fx_rate_local_base == 1.0 for row in domestic_rows)
    xccy_rows = tuple(row for row in ordinary_rows if row.rate_helper_type == "XCCY Swap")
    assert len({row.md_label for row in xccy_rows}) == 12
    assert {row.market_object_id for row in xccy_rows} == {"GBP-IN-USD"}
    assert {row.base_currency for row in xccy_rows} == {"USD"}
    assert {row.currency_code for row in xccy_rows} == {"GBP", "USD"}
    assert {row.fx_rate_local_base for row in xccy_rows if row.currency_code == "USD"} == {1.0}
    assert all(row.fx_rate_local_base > 1.0 for row in xccy_rows if row.currency_code == "GBP")
    fx_rows = tuple(row for row in ordinary_rows if row.rate_helper_type == "FX Forward")
    assert len(fx_rows) == 8
    assert len({row.md_label for row in fx_rows}) == 4
    assert {row.market_object_id for row in fx_rows} == {"EUR-IN-USD"}
    assert {row.base_currency for row in fx_rows} == {"USD"}
    assert {row.currency_code for row in fx_rows} == {"EUR", "USD"}
    helper_keys = {
        (row.market_object_type, row.market_object_id, row.md_label,
         row.cashflow_no, row.leg_no)
        for row in example.computed_helper_cashflows
    }
    assert len(helper_keys) == 10_471
    assert all(row.present_value == pytest.approx(row.amount * row.discount_factor, abs=1e-8)
               for row in example.computed_helper_cashflows)
    assert dict(example.report_output_names) == {
        "npv": "npv.csv", "cashflow": "flows.csv", "curves": "curves.csv",
    }


def test_all_raw_helpers_and_default_calibration_rows_are_accounted_for(example):
    assert dict(example.helper_count_by_curve) == _HELPER_COUNTS
    assert sum(_HELPER_COUNTS.values()) == 202
    assert example.max_abs_helper_residual < 1e-8

    rows = list(csv.reader(example.market_calibration_report.splitlines()))
    assert tuple((rows[0][0].removeprefix("#"), *rows[0][1:])) == MARKET_CALIBRATION_COLUMNS
    assert {row[1] for row in rows[1:]} == _CURVE_IDS
    result_counts = Counter(row[2] for row in rows[1:])
    assert result_counts["dayCounter"] == 10
    assert result_counts["currency"] == 10
    assert result_counts["time"] == result_counts["zeroRate"] == result_counts["discountFactor"] == 216
    assert result_counts["mdQuote"] == 202
    assert result_counts["calibrationError"] == 202
    assert result_counts["forwardRate"] == 143
    assert len(rows) == 1_216
    assert all(
        isfinite(float(row[7]))
        for row in rows[1:]
        if len(row) == 8 and row[6] == "double"
    )
    assert len(example.yield_calibrations) == 10
    assert {curve.curve_id for curve in example.yield_calibrations if curve.forward_rates is not None} == {
        "EUR3M", "GBP1D", "GBP3M", "GBP6M", "USD1D", "USD3M",
    }
    assert set(dict(example.source_sha256)) == _REQUIRED_HASHES


def test_original_fx_forwards_have_signed_settlement_legs_and_independent_npvs(example):
    trades = {trade.trade_id: trade for trade in example.pricing_result.trades}
    assert set(trades) == {"FXFWD_1Y", "FXFWD_5Y"}
    assert (trades["FXFWD_1Y"].bought_amount, trades["FXFWD_1Y"].sold_amount) == (
        11_000_000.0, 9_009_771.17020212,
    )
    assert (trades["FXFWD_5Y"].bought_amount, trades["FXFWD_5Y"].sold_amount) == (
        11_000_000.0, 9_512_182.29875867,
    )

    by_trade = {
        trade_id: sorted((row for row in example.settlement_cashflows
                          if row.trade_id == trade_id), key=lambda row: row.leg_no)
        for trade_id in trades
    }
    assert {trade_id: len(rows) for trade_id, rows in by_trade.items()} == {
        "FXFWD_1Y": 2, "FXFWD_5Y": 2,
    }
    assert [(row.leg_no, row.currency, row.amount, row.pay_date) for row in by_trade["FXFWD_1Y"]] == [
        (0, "EUR", 11_000_000.0, date(2017, 2, 6)),
        (1, "GBP", -9_009_771.17020212, date(2017, 2, 6)),
    ]
    assert [(row.leg_no, row.currency, row.amount, row.pay_date) for row in by_trade["FXFWD_5Y"]] == [
        (0, "EUR", 11_000_000.0, date(2021, 2, 5)),
        (1, "GBP", -9_512_182.29875867, date(2021, 2, 5)),
    ]
    assert example.pricing_result.npvs == pytest.approx({
        "FXFWD_1Y": 1_348.4659971147776,
        "FXFWD_5Y": 6_953.708883522078,
    }, rel=1e-11, abs=1e-7)
    valuations = {item.trade_id: item for item in example.pricing_result.valuations}
    assert valuations["FXFWD_1Y"].npv_currency == "GBP"
    assert valuations["FXFWD_1Y"].npv_local == pytest.approx(1_094.8707847653782, abs=1e-7)
    assert valuations["FXFWD_5Y"].npv_local == pytest.approx(5_645.9804834691495, abs=1e-7)
    npv_rows = {
        row["#TradeId"]: row
        for row in csv.DictReader(example.npv_report.splitlines())
    }
    flow_rows = list(csv.DictReader(example.cashflow_report.splitlines()))
    assert set(npv_rows) == set(trades)
    assert all(
        npv_rows[trade_id]["NotionalCurrency"] == "EUR"
        and float(npv_rows[trade_id]["Notional"]) == 11_000_000.0
        for trade_id in trades
    )
    assert len(flow_rows) == 4
    assert all(row["Type"] == "FxForward" and row["FlowType"] == "Notional"
               for row in flow_rows)
    assert [(row["#TradeId"], row["LegNo"], row["Currency"], row["Amount"])
            for row in flow_rows] == [
        ("FXFWD_1Y", "0", "EUR", "11000000.0000"),
        ("FXFWD_1Y", "1", "GBP", "-9009771.1702"),
        ("FXFWD_5Y", "0", "EUR", "11000000.0000"),
        ("FXFWD_5Y", "1", "GBP", "-9512182.2988"),
    ]
    for trade_id, rows in by_trade.items():
        assert sum(row.present_value_base for row in rows) == pytest.approx(
            example.pricing_result.npvs[trade_id], abs=1e-7,
        )
        report_pv_base = sum(float(row["PresentValue(Base)"]) for row in flow_rows
                             if row["#TradeId"] == trade_id)
        assert report_pv_base == pytest.approx(float(npv_rows[trade_id]["NPV(Base)"]), abs=1e-5)


def test_raw_filename_whitespace_selectors_and_trade_ids_are_data_driven(tmp_path):
    staged = _stage_raw_case(tmp_path)
    baseline = build_curvebuilding_discountratio_example(staged)
    root = ET.fromstring(staged.read_bytes())
    root.find("./Markets/Parameter[@name='pricing']").text = "pricing_snapshot"
    root.find("./Analytics/Analytic[@type='curves']/Parameter[@name='configuration']").text = "pricing_snapshot"
    root.find("./Analytics/Analytic[@type='npv']/Parameter[@name='outputFileName']").text = "value_report.csv"
    root.find("./Analytics/Analytic[@type='cashflow']/Parameter[@name='outputFileName']").text = "payment_report.csv"
    root.find("./Analytics/Analytic[@type='curves']/Parameter[@name='outputFileName']").text = "curve_report.csv"
    variant = staged.with_name("renamed-entrypoint.xml")
    variant.write_bytes(ET.tostring(root, encoding="utf-8") + b"\n  \n")

    market_path = staged.parent / "todaysmarket_discountratio_eur.xml"
    market = ET.parse(market_path)
    market_root = market.getroot()
    section_ids = {
        "YieldCurves": "curve_sources",
        "DiscountingCurves": "discount_sources",
        "IndexForwardingCurves": "index_sources",
        "FxSpots": "spot_sources",
    }
    for section, identifier in section_ids.items():
        for node in market_root.findall(f"./{section}"):
            node.set("id", identifier)
    configuration = ET.SubElement(market_root, "Configuration", id="pricing_snapshot")
    for section, identifier in section_ids.items():
        ET.SubElement(configuration, f"{section}Id").text = identifier
    market.write(market_path, encoding="utf-8", xml_declaration=True)

    portfolio_path = staged.parent / "portfolio_discountratio.xml"
    portfolio = ET.parse(portfolio_path)
    for node, identifier in zip(portfolio.findall("./Trade"), ("RENAMED_SHORT", "RENAMED_LONG")):
        node.set("id", identifier)
    portfolio.write(portfolio_path, encoding="utf-8", xml_declaration=True)
    portfolio_path.write_bytes(portfolio_path.read_bytes() + b"\n \n")
    engine_path = staged.parent.parent.parent / "Input" / "pricingengine.xml"
    engine_path.write_bytes(engine_path.read_bytes() + b"\n \n")

    actual = build_curvebuilding_discountratio_example(variant)
    assert actual.coverage.case_id == variant.name
    assert actual.coverage.selected_market_configuration == "pricing_snapshot"
    assert dict(actual.report_output_names) == {
        "npv": "value_report.csv",
        "cashflow": "payment_report.csv",
        "curves": "curve_report.csv",
    }
    assert [trade.trade_id for trade in actual.pricing_result.trades] == [
        "RENAMED_SHORT", "RENAMED_LONG",
    ]
    assert tuple(actual.pricing_result.npvs.values()) == pytest.approx(
        tuple(baseline.pricing_result.npvs.values())
    )
    assert [row.trade_id for row in actual.settlement_cashflows] == [
        "RENAMED_SHORT", "RENAMED_SHORT", "RENAMED_LONG", "RENAMED_LONG",
    ]
    assert dict(actual.source_sha256)["portfolioFile"] != dict(baseline.source_sha256)["portfolioFile"]


def test_unsupported_fx_forward_engine_fails_closed(tmp_path):
    staged = _stage_raw_case(tmp_path)
    engine_path = staged.parent.parent.parent / "Input" / "pricingengine.xml"
    engine = ET.parse(engine_path)
    engine.find("./Product[@type='FxForward']/Engine").text = "UnverifiedEngine"
    engine.write(engine_path, encoding="utf-8", xml_declaration=True)
    with pytest.raises(ValueError, match="selected FxForward engine"):
        build_curvebuilding_discountratio_example(staged)
