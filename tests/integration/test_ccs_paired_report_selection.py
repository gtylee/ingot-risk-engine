"""Paired source CLI must not construct replaced or omitted cube reports."""
import os
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import pytest

from tests.integration.test_source_ccs_paired_collateral import _stage, _run


_CAPTURE = """
import sys
from pathlib import Path
import ingot.adapters.report_inputs.exposure_ccs_mpor_reports as reports
from ingot.cli import _ordinary_run_inline
from ingot.conventions.calendar_adjustments import _isolated_cli_calendar_worker
def unexpected(*args, **kwargs):
    raise AssertionError("generic cube report is replaced or omitted")
reports.stream_ore_cube_reports = unexpected
aggregate = reports.aggregate_exposures
aggregated = []
def check_aggregate(cube, assignments, **kwargs):
    assert assignments.netting_sets == cube.trade_ids, "active CSA does not use unsecured net profiles"
    aggregated.append(assignments.netting_sets)
    return aggregate(cube, assignments, **kwargs)
reports.aggregate_exposures = check_aggregate
called = []
def wrap(name):
    fn = getattr(reports, name)
    def capture(*args, **kwargs):
        called.append(name)
        return fn(*args, **kwargs)
    setattr(reports, name, capture)
for name in ("stream_ore_paired_raw_cube", "stream_ore_net_cube_with_collateral"):
    wrap(name)
with _isolated_cli_calendar_worker():
    status = _ordinary_run_inline(Path("Input/pilot.xml"), isolated_calendar=True)
assert called == sys.argv[1:], called
assert len(aggregated) == 1, aggregated
raise SystemExit(status)
"""


def test_paired_active_cube_selection(tmp_path):
    source = os.environ.get("INGOT_CCS_NOLAG_BASE_ORACLE")
    if not source:
        pytest.skip("provide pinned ActualDate paired source")
    case = _stage(Path(source) / "ActualPairBoth/Examples", tmp_path / "Examples", "zero-EUR")
    config = case / "Input/pilot.xml"
    tree = ET.parse(config)
    xva = tree.find("./Analytics/Analytic[@type='xva']")
    output = case / "Output"
    _run((sys.executable, "-c", _CAPTURE,
          "stream_ore_paired_raw_cube", "stream_ore_net_cube_with_collateral"), case)
    full = {p.name: p.read_bytes() for p in output.glob("*.csv")}
    assert {"rawcube.csv", "netcube.csv", "xva.csv", "npv.csv"} <= full.keys()

    for want_raw, want_net in ((True, False), (False, True), (False, False)):
        xva.find("./Parameter[@name='rawCubeOutputFile']").text = "rawcube.csv" if want_raw else ""
        xva.find("./Parameter[@name='netCubeOutputFile']").text = "netcube.csv" if want_net else ""
        tree.write(config)
        expected_calls = (["stream_ore_paired_raw_cube"] if want_raw else []) + (
            ["stream_ore_net_cube_with_collateral"] if want_net else [])
        _run((sys.executable, "-c", _CAPTURE, *expected_calls), case)
        omitted = (set() if want_raw else {"rawcube.csv"}) | (
            set() if want_net else {"netcube.csv"})
        current = {p.name: p.read_bytes() for p in output.glob("*.csv")}
        assert current == {name: data for name, data in full.items() if name not in omitted}
