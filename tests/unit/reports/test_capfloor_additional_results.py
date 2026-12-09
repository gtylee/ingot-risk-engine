
from tests.fixtures.test_source_roots import NATIVE_EXAMPLES
from tests.fixtures.capfloor_comparisons import assert_capfloor_checkpoint_npvs
import csv as csv_module
from decimal import Decimal
import io
import json
from datetime import date
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from ingot.reports.additional_result_schema import NativeAdditionalResult, NativeAdditionalResultSet
from ingot.ore_definitions.npv import parse_npv_report_config
from ingot.reports.additional_result_serialization import render_configured_additional_results
from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.report_inputs.exposure_capfloor_additional_results import (
    ExposureCapFloorAdditionalReport,
    build_exposure_capfloor_additional_results,
    build_exposure_capfloor_scenario_mark_cubes,
    render_exposure_capfloor_additional_results,
)


ORE = NATIVE_EXAMPLES / 'Exposure/Input/ore_capfloor.xml'


@pytest.fixture(scope="module")
def report():
    if not ORE.exists():
        pytest.skip("pinned original Exposure source unavailable")
    return build_exposure_capfloor_additional_results(ORE)


def test_raw_source_prices_feed_the_full_cap_floor_collar_field_manifest(report):
    assert report.pricing.scope == "original_contracts_source_market_deterministic_pricing_only"
    assert report.pricing.max_independent_unit_value_error < 1e-12
    prices = {row.trade_id: row for row in report.pricing.trades}
    results = {row.trade_id: row for row in report.result_sets}
    assert set(prices) == set(results) == {"cap_01", "floor_01", "collar_02"}
    assert prices["cap_01"].usd_npv == pytest.approx(-33040.494948997621, abs=5e-7)
    assert prices["floor_01"].usd_npv == pytest.approx(17982.499505528165, abs=5e-7)
    assert prices["collar_02"].usd_npv == pytest.approx(15057.995443469454, abs=5e-7)

    for trade_id, result in results.items():
        data = result.trade_data
        assert result.instrument_results == {}
        assert result.coupon_results == {}
        assert data["PricingConfigProductType"].value == ("CapFloor_as_Swap", "Swap")
        assert data["PricingConfigModel"].value == "DiscountedCashflows"
        assert data["PricingConfigEngine"].value == "DiscountingSwapEngine"
        assert len(data["fixingDates"].value) == 43
        assert len(data["paymentDates"].value) == 43
        assert len(data["indexFixings"].value) == 43
        assert len(data["rates"].value) == len(data["amounts"].value) == 43
        assert len(data["currentNotionals"].value) == len(data["spreads"].value) == 43
        assert "optionletPV" not in data

    assert len(results["cap_01"].trade_data["capletVols"].value) == 42
    assert len(results["cap_01"].trade_data["capletAmounts"].value) == 42
    assert len(results["cap_01"].trade_data["caps"].value) == 42
    assert "floors" not in results["cap_01"].trade_data
    assert len(results["floor_01"].trade_data["floorletVols"].value) == 42
    assert len(results["floor_01"].trade_data["floorletAmounts"].value) == 42
    assert len(results["floor_01"].trade_data["floors"].value) == 42
    assert "caps" not in results["floor_01"].trade_data
    assert len(results["collar_02"].trade_data["capletVols"].value) == 42
    assert len(results["collar_02"].trade_data["floorletVols"].value) == 42
    assert results["cap_01"].trade_data["effectiveCapletVols"].value == ()
    assert results["cap_01"].trade_data["effectiveCapletVols"].preserve_empty_vector
    assert "effectiveFloorletVols" not in results["cap_01"].trade_data
    assert results["floor_01"].trade_data["effectiveFloorletVols"].value == ()
    assert results["floor_01"].trade_data["effectiveFloorletVols"].preserve_empty_vector
    assert "effectiveCapletVols" not in results["floor_01"].trade_data
    assert results["collar_02"].trade_data["effectiveCapletVols"].value == ()
    assert results["collar_02"].trade_data["effectiveFloorletVols"].value == ()


def test_rendered_rows_use_only_source_fields_and_selected_npv_precision(report):
    # Reuse the module's actual independently built result sets rather
    # than recalibrate a source market solely to check serialization.
    csv = render_configured_additional_results(parse_npv_report_config(ORE), report.result_sets)
    lines = csv.splitlines()
    assert lines[0] == "#TradeId,ResultId,ResultType,ResultValue"
    assert any(line.startswith("cap_01,fixingDates[0],date,") for line in lines)
    assert any(line.startswith("cap_01,indexFixings[0],double,") for line in lines)
    assert any(line.startswith("cap_01,caps[0],double,") for line in lines)
    assert any(line.startswith("cap_01,capletVols[0],double,") for line in lines)
    assert any(line.startswith("cap_01,capletAmounts[0],double,") for line in lines)
    assert "cap_01,effectiveCapletVols[0],double," in lines
    assert "floor_01,effectiveFloorletVols[0],double," in lines
    assert "collar_02,effectiveCapletVols[0],double," in lines
    assert "collar_02,effectiveFloorletVols[0],double," in lines
    assert len(lines) == 1625  # header plus all 1,624 source-defined result rows
    assert not any("optionletPV" in line for line in lines)


def test_report_can_reuse_the_callers_resolved_capfloor_market(monkeypatch, report):
    if not ORE.exists():
        pytest.skip("pinned original Exposure source unavailable")
    market = assemble_exposure_market(ORE)
    assert isinstance(market, ExposureMarketAssembly)
    import ingot.adapters.report_inputs.exposure_capfloor_additional_results as report_module

    def unexpected_rebuild(*_args, **_kwargs):
        raise AssertionError("CapFloor report rebuilt an already resolved market")

    monkeypatch.setattr(report_module, "assemble_exposure_market", unexpected_rebuild)
    reused = build_exposure_capfloor_additional_results(ORE, assembly=market)
    csv = render_exposure_capfloor_additional_results(ORE, assembly=market)
    assert_capfloor_checkpoint_npvs(reused.pricing.trades)
    # The fixture was assembled independently before the monkeypatch,
    # through the default builder. Check every actual optionlet/result
    # field and the entire rendered report bitwise on this platform.
    assert reused == report
    config = parse_npv_report_config(ORE)
    assert csv == render_configured_additional_results(config, report.result_sets)

    # Cross-platform stable fingerprint retains every ordered key/type,
    # text value, date and explicit empty double. Only computed numeric
    # text is excluded from this fingerprint (checked exactly above):
    # a 12-decimal libm tie is not a portability/serialization failure.
    rows = list(csv_module.reader(io.StringIO(csv)))
    assert config.additional_results_report_precision == 12
    assert len(rows) == 1625
    numeric = [r[3] for r in rows[1:] if r[2] == "double" and r[3]]
    assert len(numeric) == 1323
    assert all(Decimal(value).as_tuple().exponent == -12 for value in numeric)
    structural_rows = [
        tuple(row[:3] + (["<numeric>"] if row[2] == "double" and row[3] else [row[3]]))
        for row in rows[1:]
    ]
    payload = json.dumps([rows[0], structural_rows], separators=(",", ":")).encode()
    assert sha256(payload).hexdigest() == (
        "a8d0c934d5756e1477390a3c2e574fced83c486fad36c95237c8216dd85d5cbb"
    )


def test_empty_vector_serialization_is_explicit_and_double_only():
    with pytest.raises(ValueError, match="only an explicitly preserved vector_double"):
        NativeAdditionalResult("vector_date", (), preserve_empty_vector=True)
    with pytest.raises(ValueError, match="applies only to an empty vector"):
        NativeAdditionalResult("vector_double", (0.1,), preserve_empty_vector=True)


def test_additional_report_manifest_rejects_unknown_fields_and_bad_types(report):
    original = report.result_sets[0]
    bad = dict(original.trade_data)
    bad["optionletPV"] = NativeAdditionalResult("double", 1.0)
    invalid_set = NativeAdditionalResultSet(
        original.trade_id, bad, {}, multiplier=original.multiplier)
    with pytest.raises(ValueError, match="source manifest"):
        ExposureCapFloorAdditionalReport(report.pricing, (invalid_set, *report.result_sets[1:]))

    bad_type = dict(original.trade_data)
    bad_type["fixingDates"] = NativeAdditionalResult("vector_string", ("2026-01-01",))
    invalid_set = NativeAdditionalResultSet(
        original.trade_id, bad_type, {}, multiplier=original.multiplier)
    with pytest.raises(ValueError, match="type differs"):
        ExposureCapFloorAdditionalReport(report.pricing, (invalid_set, *report.result_sets[1:]))

    bad_empty_vector = dict(original.trade_data)
    bad_empty_vector["rates"] = NativeAdditionalResult(
        "vector_double", (), preserve_empty_vector=True)
    invalid_set = NativeAdditionalResultSet(
        original.trade_id, bad_empty_vector, {}, multiplier=original.multiplier)
    with pytest.raises(ValueError, match="limited to source effective"):
        ExposureCapFloorAdditionalReport(
            report.pricing, (invalid_set, *report.result_sets[1:]))


def test_additional_report_rejects_empty_or_duplicate_trade_coverage(report):
    with pytest.raises(ValueError, match="cover the computed raw"):
        ExposureCapFloorAdditionalReport(report.pricing, ())
    duplicated = (report.result_sets[0], report.result_sets[1], report.result_sets[0])
    with pytest.raises(ValueError, match="cover the computed raw"):
        ExposureCapFloorAdditionalReport(report.pricing, duplicated)


def test_bounded_scenario_marks_remain_separate_report_inputs(monkeypatch):
    from ingot.adapters.scenario_inputs import capfloor_types, capfloor_exposure

    observed = {}
    values = (SimpleNamespace(trade_id="cap_01"), SimpleNamespace(trade_id="floor_01"))
    monkeypatch.setattr(capfloor_exposure, "price_exposure_capfloor_paths",
        lambda assembly, paths, params, *, historical_fixings: (
            observed.update(assembly=assembly, paths=paths, params=params,
                            fixings=historical_fixings) or values))
    monkeypatch.setattr(capfloor_types, "capfloor_to_trade_mark_cube",
        lambda value: SimpleNamespace(trade_ids=(value.trade_id,)))
    fixings = {date(2016, 1, 4): .01}
    cubes = build_exposure_capfloor_scenario_mark_cubes(
        "assembly", "paths", "params", historical_fixings=fixings)
    assert tuple(cube.trade_ids for cube in cubes) == (("cap_01",), ("floor_01",))
    assert observed == {
        "assembly": "assembly", "paths": "paths", "params": "params", "fixings": fixings,
    }
