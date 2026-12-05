"""Original Example 51 through ordinary ore.xml contract and report route."""
from datetime import date
from hashlib import sha256
from io import StringIO
from pathlib import Path
import csv
from shutil import copy2

import pytest

from ingot.adapters.ore_historical_request import (historical_swap_contract,
                                                    read_historical_swap_request)
from ingot.engine import run
from ingot.historical_pricing import _source_digest, price_historical_swaps
from ingot.reports.historical_swap import render_historical_swap_reports
from ingot.reports.ore_csv import FLOW_COLUMNS, NPV_COLUMNS


CASE = Path("/Users/gordonlee/Documents/Engine/Examples/Legacy/Example_51")
ORE = CASE / "Input/ore.xml"
RAW_DIGEST = "f658a50a81789f18c8f3578fee8e8c8732342aa1296aa74a1dfeca1e502f06ca"


@pytest.fixture(scope="module")
def result():
    if not ORE.is_file():
        pytest.skip("pinned original Example 51 is unavailable")
    assert sha256(ORE.read_bytes()).hexdigest() == RAW_DIGEST
    return price_historical_swaps(ORE)


def test_ordinary_contract_and_two_original_npvs(result):
    assert historical_swap_contract(ORE)
    assert len(result.coupons) == 320
    assert sum(not coupon.settled for coupon in result.coupons) == 308
    assert dict(result.npvs) == pytest.approx({
        "Swap_Euribor": -376743.838717, "Swap_OIS": 282678.044902}, abs=1e-6)
    assert all(coupon.signed_npv == 0 for coupon in result.coupons if coupon.settled)
    assert result.request.asof == date(2016, 2, 5)


def test_ordinary_engine_routes_without_writing_original_output(monkeypatch, result):
    captured = {}
    def capture(value, output_dir, reports):
        captured.update(value=value, output_dir=output_dir, reports=reports)
    monkeypatch.setattr("ingot.engine.write_reports", capture)
    routed = run(ORE)
    assert routed.npvs == result.npvs
    assert captured["output_dir"] == CASE / "Output"
    assert captured["reports"] == {"npv": "npv.csv", "cashflow": "flows.csv"}


def test_report_schema_payment_filter_and_source_columns(result):
    rendered = render_historical_swap_reports(result)
    npv = list(csv.DictReader(StringIO(rendered["npv"])))
    flows = list(csv.DictReader(StringIO(rendered["cashflow"])))
    assert tuple(npv[0]) == NPV_COLUMNS
    assert tuple(flows[0]) == FLOW_COLUMNS
    assert len(npv) == 2 and len(flows) == 308
    assert {int(row["LegNo"]) for row in flows} == {0, 1}
    assert all(row["PayDate"] > "2016-02-05" for row in flows)
    assert any(row["AccruedAmount"] not in ("0", "0.0000", "#N/A") for row in flows)
    assert all(row["DiscountFactor"] != "#N/A" and row["PresentValue"] != "#N/A"
               for row in flows)
    assert sha256(ORE.read_bytes()).hexdigest() == RAW_DIGEST


def test_original_recorded_output_has_no_unexplained_mismatches(result):
    rendered = render_historical_swap_reports(result)
    for analytic, filename in (("npv", "npv.csv"), ("cashflow", "flows.csv")):
        actual = list(csv.DictReader(StringIO(rendered[analytic])))
        expected = list(csv.DictReader((CASE / "ExpectedOutput" / filename).open()))
        assert len(actual) == len(expected)
        mismatches = []
        for number, (left, right) in enumerate(zip(actual, expected)):
            for column, value in right.items():
                if left[column] == value:
                    continue
                try:
                    if abs(float(left[column]) - float(value)) <= 1e-8:
                        continue
                except ValueError:
                    pass
                mismatches.append((number, column, left[column], value))
        assert not mismatches


def _copied_ore(tmp_path):
    folder = tmp_path / "case" / "Input"
    folder.mkdir(parents=True)
    copy2(CASE / "Input/portfolio_swap.xml", folder / "portfolio_swap.xml")
    shared = CASE.parents[1] / "Input"
    raw = ORE.read_text().replace("../../../Input/", str(shared) + "/")
    destination = folder / "ore.xml"
    destination.write_text(raw)
    return destination


def test_changed_pricing_selector_and_today_fixing_policy_fail_closed(tmp_path):
    copy = _copied_ore(tmp_path)
    original = copy.read_text()
    assert historical_swap_contract(copy)
    assert read_historical_swap_request(copy).asof == date(2016, 2, 5)
    copy.write_text(original.replace('name="pricing">default', 'name="pricing">nonexistent'))
    with pytest.raises(ValueError, match="explicit default pricing market"):
        read_historical_swap_request(copy)
    copy.write_text(original.replace('name="implyTodaysFixings">N',
                                     'name="implyTodaysFixings">Y'))
    with pytest.raises(ValueError, match="implyTodaysFixings=N"):
        read_historical_swap_request(copy)


def test_digest_binds_all_raw_files_and_separate_curve_graph(result):
    assert len(result.source_digest) == len(result.graph_digest) == 64
    assert result.source_digest != result.graph_digest
    assert _source_digest(result.graph_digest, result.source_hashes) == result.source_digest
    assert {name for name, _ in result.source_hashes} == {
        "ore.xml", "portfolio", "fixings", "curveConfigFile", "conventionsFile",
        "marketDataFile", "marketConfigFile", "pricingEnginesFile"}
    for name, digest in result.source_hashes:
        changed = tuple((key, "0" * 64 if key == name else value)
                        for key, value in result.source_hashes)
        assert _source_digest(result.graph_digest, changed) != result.source_digest
