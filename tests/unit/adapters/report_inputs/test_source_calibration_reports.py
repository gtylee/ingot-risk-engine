"""A raw-only companion is evidence, not a synthetic completion of ORE reports."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.report_inputs.source_calibration_reports import (
    CALIBRATION_COVERAGE_FILENAME, SCOPED_CALIBRATION_FILENAME,
    SCOPED_HELPER_CASHFLOWS_FILENAME, build_requested_source_calibration_reports,
)
from ingot.reports.market_calibration import MARKET_CALIBRATION_FILENAME
from ingot.reports.market_calibration_full import MARKET_CALIBRATION_CASHFLOWS_FILENAME

EXAMPLES = Path("/private/tmp/pythonore-e2dff507c/Examples")


@pytest.fixture(scope="module")
def raw_source(tmp_path_factory):
    source = EXAMPLES / "Exposure/Input/ore_fx.xml"
    if not source.exists():
        pytest.skip("pinned raw source unavailable")
    examples = tmp_path_factory.mktemp("source-calibration") / "Examples"
    shutil.copytree(EXAMPLES / "Input", examples / "Input")
    target = examples / "Exposure/Input"
    target.mkdir(parents=True)
    shutil.copy2(source, target)
    return target / source.name


def test_disabled_calibration_never_reads_market_files(tmp_path):
    source = tmp_path / "ore.xml"
    source.write_text("""
    <ORE><Analytics><Analytic type="curves"><Parameter name="active">Y</Parameter>
    <Parameter name="outputTodaysMarketCalibration">N</Parameter>
    </Analytic></Analytics></ORE>
    """)
    assert build_requested_source_calibration_reports(source) is None


def test_raw_calibration_scoped_rates_and_complete_helper_ledgers(raw_source):
    result = build_requested_source_calibration_reports(raw_source)
    assert result is not None and not result.complete
    assert set(result.files) == {SCOPED_CALIBRATION_FILENAME,
                                 SCOPED_HELPER_CASHFLOWS_FILENAME,
                                 CALIBRATION_COVERAGE_FILENAME}
    manifest = json.loads(result.files[CALIBRATION_COVERAGE_FILENAME])
    assert "inflationCurve" in manifest["excluded_market_object_families"]
    assert "irVol" in manifest["excluded_market_object_families"]
    assert all(row["quote_status"] == "COMPUTED" for row in result.coverage)
    quotes = list(csv.DictReader(result.files[SCOPED_CALIBRATION_FILENAME].splitlines()))
    cashflows = list(csv.DictReader(result.files[SCOPED_HELPER_CASHFLOWS_FILENAME].splitlines()))
    assert len(quotes) == 2694
    assert len(cashflows) == 19027
    assert len({row["MarketObjectId"] for row in quotes}) == 24
    assert len({(row["MarketObjectId"], row["ResultId"], row["ResultKey1"],
                 row["ResultKey2"]) for row in quotes}) == len(quotes)
    for row in cashflows:
        assert float(row["PresentValue"]) == pytest.approx(
            float(row["Amount"]) * float(row["DiscountFactor"]), abs=0.0002)
    complete = {row["reference"].split("/")[-1] for row in result.coverage
                if row["cashflows_status"] == "COMPUTED"}
    assert {row["MarketObjectId"] for row in cashflows} <= complete
    assert all(row["cashflows_status"] == "COMPUTED" for row in result.coverage)
    assert manifest["cashflow_report_complete"] is False  # inflation ledgers excluded
    assert not (raw_source.parent.parent / "Output").exists()


def test_source_coverage_report_uses_original_native_ledger_schema():
    # Fresh native ORE is an optional independent test oracle, never read by
    # run() or any builder. Raw-only correctness is tested separately above.
    original = EXAMPLES / "Exposure/Input/ore_fx.xml"
    native = Path("/private/tmp/ingot-linear-native-1208/Examples/Exposure/Output/fx")
    if not original.exists() or not (native / MARKET_CALIBRATION_FILENAME).exists():
        pytest.skip("fresh independently generated ORE baseline unavailable")
    result = build_requested_source_calibration_reports(original)
    for scoped, full in ((SCOPED_CALIBRATION_FILENAME, MARKET_CALIBRATION_FILENAME),
                         (SCOPED_HELPER_CASHFLOWS_FILENAME, MARKET_CALIBRATION_CASHFLOWS_FILENAME)):
        actual = list(csv.reader(result.files[scoped].splitlines()))
        with (native / full).open() as stream:
            expected = list(csv.reader(stream))
        ids = {row[1] for row in actual[1:]}
        assert actual[0] == expected[0]
        expected = [r for r in expected[1:] if r[0] == "yieldCurve" and r[1] in ids]
        assert len(actual) - 1 == len(expected)
        for row, ref in zip(actual[1:], expected):
            assert len(row) == len(ref)
            for a, b in zip(row, ref):
                if a == b:
                    continue
                assert float(a) == pytest.approx(float(b), abs=1e-6, rel=0.0)
