"""Native-first CPI level coverage on ordinary ORE pricing/XVA report requests."""
from __future__ import annotations

import csv
import json
import os
import re
import shutil
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.report_inputs.source_cpi_calibration import (
    CPI_CALIBRATION_CASHFLOWS_FILENAME, CPI_CALIBRATION_DETAILS_FILENAME,
)

from .cases import _execute, _named, _raw_hashes, _stage, _treasury, original_sources

pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                                reason="independent native ORE CLI comparison is opt-in")


def _stage_curves_book(source, root, *, missing_base_fixing):
    swap, _, _, fx, _ = _treasury(source)
    case = _stage(
        source, root, "capfloor", (swap, _named(fx, "Treasury-FX", "CPTY_A")),
        analytics=("npv", "cashflow", "curves", "simulation", "xva"), seed=487,
    )
    sim = case / "Input/simulation.xml"
    simulation = ET.parse(sim)
    simulation.find("./Parameters/Samples").text = "8"
    simulation.write(sim)

    entry = case / "Input/ore.xml"
    run = ET.parse(entry)
    run.find("./Setup/Parameter[@name='continueOnError']").text = "true"
    curves = run.find("./Analytics/Analytic[@type='curves']")
    curves.find("Parameter[@name='configuration']").text = "cpi_report"
    curves.find("Parameter[@name='grid']").text = "36,1M"
    curves.find("Parameter[@name='outputFileName']").text = "selected_curves.csv"
    run.write(entry)

    market_file = case.parent / "Input/todaysmarket.xml"
    market = ET.parse(market_file)
    selected = ET.SubElement(market.getroot(), "Configuration", id="cpi_report")
    # The report uses local rates rather than the native default's EUR
    # collateral role. Only explicitly selected CPI indexes are requested.
    ET.SubElement(selected, "DiscountingCurvesId").text = "ois"
    ET.SubElement(selected, "IndexForwardingCurvesId").text = "default"
    ET.SubElement(selected, "ZeroInflationIndexCurvesId").text = "two_indexes"
    mapping = ET.SubElement(market.getroot(), "ZeroInflationIndexCurves", id="two_indexes")
    ET.SubElement(mapping, "ZeroInflationIndexCurve", name="USCPI").text = (
        "Inflation/USCPI/USCPI_ZC_Swaps"
    )
    ET.SubElement(mapping, "ZeroInflationIndexCurve", name="UKRPI").text = (
        "Inflation/UKRPI/UKRPI_ZC_Swaps"
    )
    market.write(market_file)

    if missing_base_fixing:
        fixings = case.parent / "Input/fixings_20160205.txt"
        data, removed = re.subn(rb"(?m)^2015-11-01[ \t]+USCPI[ \t]+[^\r\n]*\r?\n",
                                b"", fixings.read_bytes())
        assert removed == 1
        fixings.write_bytes(data)
    return case


@pytest.mark.parametrize("missing_base_fixing", (False, True))
def test_curves_use_explicit_cpi_role_and_require_history(original_sources, tmp_path, missing_base_fixing):
    candidate = _stage_curves_book(
        original_sources, tmp_path / "ingot", missing_base_fixing=missing_base_fixing,
    )
    shutil.copytree(tmp_path / "ingot", tmp_path / "native")
    native = tmp_path / "native/Examples/Case"
    raw = _raw_hashes(candidate)
    assert _raw_hashes(native) == raw
    reference = _execute(native, native=True)
    assert reference.returncode == 0, reference.stdout + reference.stderr
    expected_report = native / "Output/selected_curves.csv"
    with expected_report.open() as stream:
        expected = list(csv.reader(stream))
    assert len(expected) == 37  # original 36 monthly grid points and header
    assert {"UKRPI", "USCPI"} & set(expected[0]) == (
        {"UKRPI"} if missing_base_fixing else {"UKRPI", "USCPI"}
    )
    assert {"EUHICP", "EUHICPXT", "FRHICP", "ZACPI"}.isdisjoint(expected[0])

    actual_run = _execute(candidate)
    assert actual_run.returncode == 0, actual_run.stdout + actual_run.stderr
    output = candidate / "Output"
    manifest = json.loads((output / "ingot_original_report_manifest.json").read_text())
    artifacts = {row["name"]: row for row in manifest["artifacts"]}
    assert manifest["core_analytics_complete"] and not manifest["complete"]
    assert artifacts["market_calibration"]["status"] == "PARTIAL"
    if missing_base_fixing:
        assert artifacts["curves"]["status"] == "PARTIAL"
        assert not (output / "selected_curves.csv").exists()
        with (output / "selected_curves_coverage.csv").open() as stream:
            unsupported = [row for row in csv.DictReader(stream) if row["Status"] == "UNSUPPORTED"]
        assert [row["Column"] for row in unsupported] == ["USCPI"]
        assert "base-month fixing" in unsupported[0]["Blocker"]
        report = output / "selected_curves_supported.csv"
    else:
        assert artifacts["curves"]["status"] == "COMPLETE"
        assert artifacts["curves"]["row_count"] == 36
        report = output / "selected_curves.csv"
    with report.open() as stream:
        actual = list(csv.reader(stream))
    assert actual[0] == expected[0]
    for a, b in zip(actual[1:], expected[1:], strict=True):
        assert a[:2] == b[:2]
        assert all(re.fullmatch(r"-?\d+\.\d{15}", value) for value in a[2:])
        assert tuple(map(float, a[2:])) == pytest.approx(tuple(map(float, b[2:])), abs=5e-12, rel=0)
    assert _raw_hashes(candidate) == _raw_hashes(native) == raw
    status = "PARTIAL" if missing_base_fixing else "COMPLETE"
    for artifact in ("market_calibration_cpi_details", "market_calibration_cpi_cashflows"):
        assert artifacts[artifact]["status"] == status
        assert bool(artifacts[artifact]["blockers"]) is missing_base_fixing
    assert not (output / "todaysmarketcalibration.csv").exists()
    assert not (output / "todaysmarketcalibration_cashflows.csv").exists()
    _compare_cpi_calibration(output, native / "Output", missing_base_fixing=missing_base_fixing)


def _compare_cpi_calibration(candidate, native, *, missing_base_fixing):
    for scoped, full, is_details in (
        (CPI_CALIBRATION_DETAILS_FILENAME, "todaysmarketcalibration.csv", True),
        (CPI_CALIBRATION_CASHFLOWS_FILENAME, "todaysmarketcalibration_cashflows.csv", False),
    ):
        with (native / full).open() as stream:
            header, *native_rows = list(csv.reader(stream))
        expected = [row for row in native_rows if row[0] == "inflationCurve"]
        with (candidate / scoped).open() as stream:
            actual_header, *actual = list(csv.reader(stream))
        assert actual_header == header
        assert len(actual) == len(expected) == (
            (68 if missing_base_fixing else 136) if is_details else (32 if missing_base_fixing else 64)
        )
        assert {row[1] for row in actual} == (
            {"UKRPI_ZC_Swaps"} if missing_base_fixing else {"USCPI_ZC_Swaps", "UKRPI_ZC_Swaps"}
        )
        for row, ref in zip(actual, expected, strict=True):
            if is_details:
                assert row[:7] == ref[:7]
                if row[2] in {"zeroRate", "cpi"}:
                    assert float(row[-1]) == pytest.approx(float(ref[-1]), abs=1e-8, rel=0)
                else:
                    assert row[-1] == ref[-1]
            else:
                numeric_tolerances = {
                    "Amount": 1e-6, "DiscountFactor": 1e-10, "PresentValue": 1e-6,
                    "PresentValue(Base)": 1e-6, "fixingValue": 1e-9,
                }
                for field, a, b in zip(header, row, ref, strict=True):
                    if field in numeric_tolerances and b != "#N/A":
                        assert float(a) == pytest.approx(float(b), abs=numeric_tolerances[field], rel=0)
                    else:
                        assert a == b
