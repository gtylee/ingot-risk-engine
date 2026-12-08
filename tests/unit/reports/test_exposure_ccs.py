"""Original Exposure CCS deterministic report contracts."""
from __future__ import annotations

import csv
from datetime import date
from io import StringIO
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest
import QuantLib as ql

from ingot.adapters.report_inputs.exposure_ccs_report import (
    build_original_exposure_ccs_reports, render_original_exposure_ccs_reports,
)
from ingot.adapters.report_inputs.exposure_ccs_types import ExposureCCSReportError
from ingot.reports.ore_cashflow import OreCashflowReportRow
from ingot.reports.ore_csv_schema import FLOW_COLUMNS


ENTRY = Path(
    "/private/tmp/pythonore-native-coverage-20261204-final/exposure_capfloor_xva/native/"
    "Examples/Exposure/Input/ore_ccs.xml"
)


@pytest.mark.skipif(not ENTRY.is_file(), reason="pinned raw Exposure CCS entrypoint unavailable")
def test_alternate_source_report_base_fails_before_ccs_valuation(tmp_path):
    root = ET.parse(ENTRY).getroot()
    parameter = root.find("./Analytics/Analytic[@type='npv']/Parameter[@name='baseCurrency']")
    assert parameter is not None
    parameter.text = "USD"
    altered = tmp_path / "ore_ccs.xml"
    ET.ElementTree(root).write(altered, encoding="utf-8", xml_declaration=True)
    with pytest.raises(ExposureCCSReportError, match="supports only EUR base currency, not 'USD'"):
        build_original_exposure_ccs_reports(altered)


@pytest.fixture(scope="module")
def population():
    if not ENTRY.is_file():
        pytest.skip("pinned raw Exposure CCS entrypoint unavailable")
    return build_original_exposure_ccs_reports(ENTRY)


def _rows(population):
    rendered = render_original_exposure_ccs_reports(population)
    cashflow = list(csv.DictReader(StringIO(rendered["flows.csv"])))
    additional = list(csv.DictReader(StringIO(rendered["additional_results.csv"])))
    return rendered, cashflow, additional


def _cashflow_row(**values):
    row = {
        "trade_id": "cross-currency",
        "trade_type": "Swap",
        "cashflow_no": 1,
        "leg_no": 0,
        "payment_date": date(2026, 1, 2),
        "flow_type": "Interest",
        "amount": 100.0,
        "currency": "USD",
        "coupon": 0.02,
        "accrual": 0.5,
        "accrual_start": date(2025, 7, 2),
        "accrual_end": date(2026, 1, 2),
        "accrued_amount": None,
        "fixing_date": None,
        "fixing_value": None,
        "notional": 10000.0,
        "discount_factor": 0.99,
        "present_value": 99.0,
        "fx_rate_local_to_base": 1.1,
        "present_value_base": 108.9,
        "base_currency": "USD",
    }
    row.update(values)
    return OreCashflowReportRow(**row)


def test_shared_cashflow_row_requires_explicit_base_currency_and_paired_conversion():
    with pytest.raises(ValueError, match="currencies must be explicit"):
        _cashflow_row(base_currency="")
    assert _cashflow_row().base_currency == "USD"
    with pytest.raises(ValueError, match="must be supplied together"):
        _cashflow_row(present_value_base=None)


def test_source_bound_reports_cover_every_unpaid_original_flow(population):
    rendered, flows, additional = _rows(population)
    assert tuple(next(csv.reader(StringIO(rendered["flows.csv"])))) == FLOW_COLUMNS
    assert len(flows) == len(population.diagnostic.flows) == 226
    assert {row["#TradeId"] for row in flows} == {
        "CCSwap", "XCCY_Swap_EUR_USD", "XCCY_Swap_EUR_USD_RESET",
    }
    assert len(additional) == sum(len(item.trade_data) for item in population.additional_results)
    assert dict(population.source_sha256)["oreXml"]
    assert dict(population.source_sha256)["portfolio_ccs.xml"]
    assert population.scenario_limitation.startswith("Existing resettable ExposureCCSPathValues")
    assert rendered == render_original_exposure_ccs_reports(population)


def test_native_additional_results_are_computed_in_source_currency(population):
    result_sets = {item.trade_id: item for item in population.additional_results}
    diagnostic_by_trade = {}
    for flow in population.diagnostic.flows:
        diagnostic_by_trade.setdefault(flow.trade_id, []).append(flow)

    reset = result_sets["XCCY_Swap_EUR_USD_RESET"].trade_data
    assert reset["PricingConfigProductType"].value == "CrossCurrencySwap"
    assert reset["PricingConfigModel"].value == "DiscountedCashflows"
    assert reset["PricingConfigEngine"].value == "DiscountingCrossCurrencySwapEngine"
    assert reset["isdaAssetClass"].value == "Interest Rate"
    assert reset["isdaBaseProduct"].value == "IR Swap"
    assert reset["index[1]"].value == "USDLibor6M Actual/360"
    assert reset["index[2]"].value == "Euribor6M Actual/360"
    assert reset["isdaSubProduct"].value == "Basis"
    assert reset["notionalCurrency[1]"].value == "USD"
    assert reset["notionalCurrency[2]"].value == "EUR"
    assert reset["isPayer[1]"].value is False
    assert reset["isPayer[2]"].value is True
    assert reset["originalNotional[1]"].value == pytest.approx(100_000_000)
    assert reset["originalNotional[2]"].value == pytest.approx(88_312_931.57)

    common_fields = {
        "startDate", "isdaAssetClass", "isdaBaseProduct", "isdaSubProduct", "isdaTransaction",
        "PricingConfigProductType", "PricingConfigModel", "PricingConfigEngine",
    }
    per_leg_fields = {
        "legType", "isPayer", "notionalCurrency", "legNPV", "legNPVCCY",
        "originalNotional", "amount", "paymentDate", "currentNotional", "rate",
    }
    expected_original_notionals = {
        "CCSwap": (10_000_000, 11_000_000),
        "XCCY_Swap_EUR_USD": (100_000_000, 88_312_931.57),
        "XCCY_Swap_EUR_USD_RESET": (100_000_000, 88_312_931.57),
    }
    for trade_id, result_set in result_sets.items():
        floating_legs = (1,) if trade_id == "CCSwap" else (1, 2)
        for leg, notional in enumerate(expected_original_notionals[trade_id], start=1):
            assert result_set.trade_data[f"originalNotional[{leg}]"].value == pytest.approx(notional)
        expected_fields = set(common_fields)
        expected_types = {key: "string" for key in common_fields}
        for leg in (1, 2):
            expected_fields.update(f"{field}[{leg}]" for field in per_leg_fields)
            expected_types.update({
                f"legType[{leg}]": "string",
                f"isPayer[{leg}]": "bool",
                f"notionalCurrency[{leg}]": "string",
                f"legNPV[{leg}]": "double",
                f"legNPVCCY[{leg}]": "double",
                f"originalNotional[{leg}]": "double",
                f"amount[{leg}]": "double",
                f"paymentDate[{leg}]": "string",
                f"currentNotional[{leg}]": "double",
                f"rate[{leg}]": "double",
            })
        for leg in floating_legs:
            expected_fields.update({f"index[{leg}]", f"spread[{leg}]"})
            expected_types.update({f"index[{leg}]": "string", f"spread[{leg}]": "double"})
        assert set(result_set.trade_data) == expected_fields
        assert {key: value.result_type for key, value in result_set.trade_data.items()} == expected_types

    for trade_id, result_set in result_sets.items():
        flows = diagnostic_by_trade[trade_id]
        npv_currency = "EUR" if trade_id == "CCSwap" else "USD"
        npv_to_eur = next(flow.fx_local_to_eur for flow in flows if flow.currency == npv_currency)
        for original_leg in (0, 1):
            leg_flows = [flow for flow in flows if int(flow.flow_id.split(":")[1]) == original_leg]
            expected_local = sum(flow.signed_amount_local * flow.discount_factor for flow in leg_flows)
            expected_npv_currency = sum(flow.present_value_eur for flow in leg_flows) / npv_to_eur
            assert result_set.trade_data[f"legNPVCCY[{original_leg + 1}]"].value == pytest.approx(
                expected_local, abs=2e-8,
            )
            assert result_set.trade_data[f"legNPV[{original_leg + 1}]"].value == pytest.approx(
                expected_npv_currency, abs=2e-8,
            )
        assert result_set.instrument_results == {}


def test_cashflow_signs_numbers_fixings_and_accrued_amount(population):
    _, flows, _ = _rows(population)
    by_key = {(row["#TradeId"], int(row["LegNo"]), int(row["CashflowNo"])): row for row in flows}

    # ORE numbers principal exchanges within each appended notional leg and
    # keeps the initial as-of event in the numbering even though it is omitted.
    reset_start = by_key[("XCCY_Swap_EUR_USD_RESET", 3, 3)]
    assert reset_start["FlowType"] == "Notional"
    assert reset_start["PayDate"] == "2016-08-05"
    assert reset_start["fixingDate"] == "2016-08-03"
    assert float(reset_start["fixingValue"]) == pytest.approx(
        1 / next(flow.source_fx_usd_per_eur for flow in population.diagnostic.flows
                 if flow.flow_id == "XCCY_Swap_EUR_USD_RESET:1:2:start"),
        abs=5e-11,
    )
    assert float(reset_start["Amount"]) > 0
    assert reset_start["Coupon"] == reset_start["Accrual"] == reset_start["Notional"] == "#N/A"

    projected = by_key[("XCCY_Swap_EUR_USD_RESET", 1, 2)]
    assert projected["FlowType"] == "InterestProjected"
    assert projected["fixingDate"] == "2016-08-03"
    source_coupon = next(flow for flow in population.diagnostic.flows
                         if flow.flow_id == "XCCY_Swap_EUR_USD_RESET:1:2:coupon")
    assert float(projected["Amount"]) == pytest.approx(source_coupon.signed_amount_local, abs=5e-5)
    assert float(projected["fixingValue"]) == pytest.approx(source_coupon.rate - 0.015, abs=5e-11)

    fixed = by_key[("CCSwap", 1, 1)]
    elapsed = ql.ActualActual(ql.ActualActual.ISDA).yearFraction(
        ql.Date(2, 3, 2015), ql.Date(5, 2, 2016),
    )
    assert float(fixed["AccruedAmount"]) == pytest.approx(
        11_000_000 * 0.02 * elapsed, abs=5e-5,
    )
    assert fixed["FlowType"] == "Interest"


def test_raw_request_must_enable_both_requested_reports(population, tmp_path):
    # The population is source-bound already; a different entrypoint cannot be
    # relabelled to reuse its report request.
    assert dict(population.source_sha256)["oreXml"]
    with pytest.raises(ExposureCCSReportError, match="source CCS valuation failed"):
        build_original_exposure_ccs_reports(tmp_path / "ore_ccs.xml")
