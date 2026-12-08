from datetime import date
from pathlib import Path

import pytest

from ingot.adapters.report_inputs.original_curves import (
    ORE_SOURCE_COMMIT, CurvesColumnCoverage,
    inspect_original_curves_report, render_original_curve_diagnostics,
)
from ingot.reports.curves import render_curves_csv
from ingot.ore_definitions.curves import UnsupportedCurvesReport


ENGINE_EXAMPLES = Path("/private/tmp/engine-ore-diag-bf4232/Examples")
PYTHONORE_EXAMPLES = Path("/private/tmp/pythonore-e2dff507c/Examples")
SUPPORTED = (
    "CHF", "EUR", "GBP", "JPY", "USD",
    "BANK_EUR_BORROW", "BANK_EUR_LEND", "BENCHMARK_EUR", "BOND_YIELD_EUR",
    "CHF-LIBOR-3M", "CHF-LIBOR-6M", "CHF-TOIS", "EUR-EONIA",
    "EUR-EURIBOR-12M", "EUR-EURIBOR-1M", "EUR-EURIBOR-3M", "EUR-EURIBOR-6M",
    "GBP-LIBOR-3M", "GBP-LIBOR-6M", "GBP-SONIA", "JPY-LIBOR-6M", "JPY-TONAR",
    "USD-FedFunds", "USD-LIBOR-3M", "USD-LIBOR-6M", "USD-SIFMA",
    "BANK", "BOND_YIELD_EUR_OVER_OIS", "CPTY_A", "CPTY_B", "CPTY_C",
)
ORIGINAL_CURVES_CASES = (
    "Exposure/ore_fx.xml", "Exposure/ore_fra.xml", "Exposure/ore_capfloor.xml",
    "Exposure/ore_ccs.xml", "Exposure/ore_swaption.xml",
    "ExposureWithCollateral/ore_mpor.xml",
)
EXPECTED_SUPPORTED = {case: SUPPORTED if case.startswith("Exposure/") else ()
                      for case in ORIGINAL_CURVES_CASES}


def _entrypoint(case_id: str) -> Path:
    examples = PYTHONORE_EXAMPLES if case_id.startswith("ExposureWithCollateral/") else ENGINE_EXAMPLES
    group, filename = case_id.split("/")
    return examples / group / "Input" / filename


def test_six_original_raw_curves_requests_report_supported_columns_and_blockers():
    if not ENGINE_EXAMPLES.is_dir() or not PYTHONORE_EXAMPLES.is_dir():
        pytest.skip("pinned read-only ORE and PythonORE input checkouts are unavailable")
    assert ORE_SOURCE_COMMIT == "bf423b2bfe863914618ff8062a28c58038a0d0ab"
    assert tuple(EXPECTED_SUPPORTED) == ORIGINAL_CURVES_CASES
    for case_id, supported_names in EXPECTED_SUPPORTED.items():
        report = inspect_original_curves_report(_entrypoint(case_id))
        assert report.case_id == case_id
        assert report.asof == date(2016, 2, 5)
        assert report.request.output_file_name == "curves.csv"
        assert report.request.output_todays_market_calibration
        assert report.request.todays_market_calibration_precision == 8
        assert report.grid[0] == ("1M", date(2016, 3, 7))
        assert len(report.grid) == 240
        assert report.grid[-1][0] == "20Y"
        assert len(report.columns) == 37
        assert report.supported_column_names == supported_names
        assert len(report.blocked_columns) == 37 - len(supported_names)
        assert report.market_calibration_blocker
        assert not report.complete_curves_csv_available
        assert not report.complete_original_request_available
        assert report.source_hashes
        for column in report.columns:
            if column.computed:
                assert len(column.values) == len(report.grid)
                assert column.source_hashes == report.source_hashes
                assert all(value > 0 for value in column.values)
            else:
                assert column.blocker
                assert not column.source_hashes
        if supported_names:
            import csv
            from io import StringIO
            diagnostics = render_original_curve_diagnostics(report)
            reader = csv.DictReader(StringIO(diagnostics["curves_supported.csv"]))
            assert reader.fieldnames == ["#Tenor", "Date", *supported_names]
            rows = list(reader)
            assert len(rows) == 240
            # Saved native reports are optional external verification fixtures,
            # never given to the source assembly above.
            name = Path(case_id).stem.removeprefix("ore_")
            native_prefix = (Path("/private/tmp/ingot-ccs-native-diagnosis-20261207-a")
                             if name == "ccs" else Path("/private/tmp/ingot-linear-native-1208"))
            native_root = native_prefix / "Examples/Exposure"
            native_file = native_root / "Output" / name / "curves.csv"
            native_input = native_root / "Input" / f"ore_{name}.xml"
            if native_file.is_file() and native_input.is_file():
                assert native_input.read_bytes() == _entrypoint(case_id).read_bytes()
                with native_file.open() as stream:
                    native_rows = list(csv.DictReader(stream))
                assert len(native_rows) == len(rows)
                for actual, expected in zip(rows, native_rows, strict=True):
                    assert (actual["#Tenor"], actual["Date"]) == (expected["#Tenor"], expected["Date"])
                    for column in supported_names:
                        assert float(actual[column]) == pytest.approx(
                            float(expected[column]), abs=5e-12, rel=0)
            statuses = list(csv.DictReader(StringIO(diagnostics["curves_coverage.csv"])))
            assert len(statuses) == 37
            assert sum(row["Status"] == "COMPUTED" for row in statuses) == 31
            assert {row["#Role"] for row in statuses if row["Status"] == "UNSUPPORTED"} == {"inflation"}
        with pytest.raises(ValueError, match="complete curves.csv unavailable"):
            render_curves_csv(report.report_values)


def test_curves_coverage_cannot_claim_values_without_matching_source_evidence():
    with pytest.raises(ValueError, match="computed curves column"):
        CurvesColumnCoverage("discount", "EUR", "Yield/EUR/EUR1D", (1.0,), (), "")
    with pytest.raises(ValueError, match="unsupported curves column"):
        CurvesColumnCoverage("credit", "BANK", "Default/EUR/BANK", None,
                             (("ore.xml", "0" * 64),), "unbuilt")
