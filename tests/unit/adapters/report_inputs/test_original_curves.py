from datetime import date
from pathlib import Path

import pytest

from ingot.adapters.report_inputs.original_curves import (
    ORE_SOURCE_COMMIT, ORIGINAL_CURVES_CASES, CurvesColumnCoverage,
    inspect_original_curves_report,
)
from ingot.reports.curves import render_curves_csv
from ingot.ore_definitions.curves import UnsupportedCurvesReport


ENGINE_EXAMPLES = Path("/private/tmp/engine-ore-diag-bf4232/Examples")
PYTHONORE_EXAMPLES = Path("/private/tmp/pythonore-e2dff507c/Examples")
EXPECTED_SUPPORTED = {
    "Exposure/ore_fx.xml": ("EUR", "USD", "EUR-EONIA", "USD-FedFunds"),
    "Exposure/ore_fra.xml": ("EUR", "EUR-EONIA", "EUR-EURIBOR-6M", "USD-FedFunds"),
    "Exposure/ore_capfloor.xml": ("USD", "USD-FedFunds", "USD-LIBOR-3M"),
    "Exposure/ore_ccs.xml": (
        "EUR", "USD", "EUR-EONIA", "EUR-EURIBOR-3M", "EUR-EURIBOR-6M",
        "USD-FedFunds", "USD-LIBOR-6M"),
    "Exposure/ore_swaption.xml": ("EUR", "EUR-EONIA", "EUR-EURIBOR-3M"),
    "ExposureWithCollateral/ore_mpor.xml": (),
}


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
        assert report.grid[-1][0] == "240M"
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
        with pytest.raises(ValueError, match="complete curves.csv unavailable"):
            render_curves_csv(report.report_values)


def test_curves_coverage_cannot_claim_values_without_matching_source_evidence():
    with pytest.raises(ValueError, match="computed curves column"):
        CurvesColumnCoverage("discount", "EUR", "Yield/EUR/EUR1D", (1.0,), (), "")
    with pytest.raises(ValueError, match="unsupported curves column"):
        CurvesColumnCoverage("credit", "BANK", "Default/EUR/BANK", None,
                             (("ore.xml", "0" * 64),), "unbuilt")
