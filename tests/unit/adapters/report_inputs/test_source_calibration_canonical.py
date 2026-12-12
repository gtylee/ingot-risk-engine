"""A canonical aggregate is a proof of exact source identities, not row counts."""
from datetime import date
from types import SimpleNamespace

import pytest

from ingot.adapters.report_inputs import source_calibration_canonical as canonical
from ingot.adapters.report_inputs.source_calibration_capture import (
    CalibrationCapture, CalibrationEvidence, CalibrationFamily as F, CalibrationObject,
)
from ingot.adapters.report_inputs.source_calibration_demand import CalibrationDemandPlan
from ingot.reports.market_calibration import YieldCalibration


def test_distinct_families_need_unique_native_wire_key_even_if_source_references_differ():
    nominal = CalibrationObject(F.NOMINAL, "Yield/USD/shared-wire-id")
    dividend = CalibrationObject(F.DIVIDEND, "Equity/USD/shared-wire-id")
    assert nominal != dividend and nominal.wire_key == dividend.wire_key
    with pytest.raises(ValueError, match="collide"):
        CalibrationDemandPlan((nominal,), (dividend,))


def test_extra_row_cannot_replace_missing_source_object(monkeypatch):
    ref = "Yield/USD/expected"
    expected = CalibrationObject(F.NOMINAL, ref)
    other = CalibrationObject(F.NOMINAL, "Yield/USD/dormant")
    plan = CalibrationDemandPlan((expected,), ())
    capture = CalibrationCapture(curves_report_completed=True)
    detail = YieldCalibration("dormant", "USD", "Actual/360", (date(2026, 1, 5),),
                              (1.,), (.02,), (.98,), ())
    capture.add(CalibrationEvidence(other, detail, helper_bearing=False))
    monkeypatch.setattr(canonical, "plan_source_calibration", lambda _: plan)
    hashes = tuple((key, "a"*64) for key in
                   ("oreXml", "marketConfigFile", "curveConfigFile", "conventionsFile",
                    "marketDataFile", "fixingDataFile"))
    assembly = SimpleNamespace(source_sha256=dict(hashes))
    artifacts = tuple(dict(name=name, status="COMPLETE") for name in
                      ("npv", "curves", "scenario_cube", "aggregation_scenario_data", "static_credit_and_exposure"))
    result, blockers = canonical.assemble_canonical_calibration(assembly, capture,
                                                                artifacts=artifacts, source_hashes=hashes)
    assert result is None
    assert blockers == (
        "missing measured detail or helper coverage: nominal yield: Yield/USD/expected",
        "unplanned measured source object: nominal yield: Yield/USD/dormant",
    )
