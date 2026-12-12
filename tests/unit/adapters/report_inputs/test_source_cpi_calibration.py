"""CPI calibration coverage keeps missing ledgers distinct from curve data."""
from __future__ import annotations

import pytest

from ingot.adapters.report_inputs import curvebuilding_inflation
from ingot.adapters.report_inputs.original_curves import inspect_original_curves_report
from ingot.adapters.report_inputs.source_cpi_calibration import (
    CPI_CALIBRATION_CASHFLOWS_FILENAME, CPI_CALIBRATION_DETAILS_FILENAME,
    publish_cpi_calibration,
)
from ingot.market_builders import inflation_evidence
from tests.fixtures.test_source_roots import NATIVE_EXAMPLES


def test_curve_levels_and_details_survive_failed_capture_of_helper_ledgers(monkeypatch):
    entry = NATIVE_EXAMPLES / "Exposure/Input/ore_fra.xml"
    if not entry.is_file():
        pytest.skip("pinned original Exposure raw inputs unavailable")
    original = curvebuilding_inflation.calibrate_ore_inflation_curve
    observed = []

    def count(*, reference, **arguments):
        observed.append(reference)
        return original(reference=reference, **arguments)

    def no_exchange(*args, **kwargs):
        raise ValueError("simulated unavailable live indexed cashflow")

    monkeypatch.setattr(curvebuilding_inflation, "calibrate_ore_inflation_curve", count)
    monkeypatch.setattr(inflation_evidence, "_observe_exchange", no_exchange)
    curves = inspect_original_curves_report(entry, capture_cpi_evidence=True)
    selected = tuple(col.reference for col in curves.columns if col.role == "inflation")
    assert len(selected) == 6 and tuple(observed) == selected
    assert curves.complete_curves_csv_available
    reports, artifacts = publish_cpi_calibration(
        requested_references=selected, objects=curves.inflation_calibrations,
        source_blockers={}, source_hashes=curves.source_hashes, precision=8,
    )
    assert set(reports) == {CPI_CALIBRATION_DETAILS_FILENAME}
    assert CPI_CALIBRATION_CASHFLOWS_FILENAME not in reports
    detail, cashflows = artifacts
    assert detail["status"] == "COMPLETE" and detail["row_count"] == 392
    assert not detail["blockers"]
    assert cashflows["status"] == "UNSUPPORTED" and len(cashflows["blockers"]) == 6
    assert all("simulated unavailable live indexed cashflow" in b for b in cashflows["blockers"])
    assert not curves.complete_original_request_available
