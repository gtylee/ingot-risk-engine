"""Native inactive side files are valid only after explicit source validation."""

from tests.fixtures.test_source_roots import NATIVE_ROOT
from dataclasses import replace
from datetime import date
from hashlib import sha256
from pathlib import Path

import pytest

from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.report_inputs.inactive_csa_side_source import build_source_inactive_csa_side_reports
from ingot.errors import UnsupportedInputError
from ingot.reports.inactive_csa_side import (
    InactiveCsaSideReportInputs, render_inactive_csa_side_reports,
)


def test_inactive_only_side_schema_and_dates():
    dates = (date(2024,2,1),date(2024,5,1),date(2025,2,1))
    inputs = InactiveCsaSideReportInputs(dates, {"CP-1":False}, False, False, False)
    reports = render_inactive_csa_side_reports(inputs)
    assert reports["cva_sensitivity_nettingset_CP-1.csv"] == (
        "#NettingSet,Time,CvaHazardRateSensitivity,CvaSpreadSensitivity\n")
    rows = reports["colva_nettingset_CP-1.csv"].splitlines()
    assert rows[1] == "CP-1,#N/A,#N/A,#N/A,#N/A,0.0000,#N/A,0.0000"
    assert rows[2] == "CP-1,2024-05-01,0.2459,0.0000,0.0000,0.0000,0.0000,0.0000"
    for settings in ({"netting_csa_active": {"CP-1": True}},
                     {"cva_sensitivity_active": True},
                     {"colva_active": True}, {"collateral_floor_active": True}):
        with pytest.raises(ValueError, match="explicitly inactive"):
            replace(inputs, **settings)


SOURCE = NATIVE_ROOT / 'Examples/Exposure/Input/ore_fx.xml'


@pytest.mark.skipif(not SOURCE.is_file(), reason="pinned source unavailable")
def test_source_side_reports_require_same_csa_and_analytic_contract():
    assembly = assemble_exposure_market(SOURCE)
    dates = (assembly.asof, date(2016,5,6))
    digest = sha256((SOURCE.parent/"netting.xml").read_bytes()).hexdigest()
    args = {"netting_sets": ("CPTY_A",), "dates": dates}
    files = build_source_inactive_csa_side_reports(
        assembly, expected_netting_sha256=digest, **args)
    assert files["colva_nettingset_CPTY_A.csv"].splitlines()[-1] == (
        "CPTY_A,2016-05-06,0.2486,0.0000,0.0000,0.0000,0.0000,0.0000")
    with pytest.raises(UnsupportedInputError, match="CSA source differs"):
        build_source_inactive_csa_side_reports(
            assembly, expected_netting_sha256="0"*64, **args)
    xva = assembly.report_request.by_name["xva"]
    active = replace(xva, parameters={**xva.parameters, "cvaSensi": "Y"})
    forged = replace(assembly, report_request=replace(assembly.report_request,
        analytics=tuple(active if item.name == "xva" else item
                        for item in assembly.report_request.analytics)))
    with pytest.raises(UnsupportedInputError, match="flags differ"):
        build_source_inactive_csa_side_reports(forged, expected_netting_sha256=digest, **args)
