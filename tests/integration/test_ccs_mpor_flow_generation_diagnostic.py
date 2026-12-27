"""Independent native flow-depth diagnostic; fixture artifacts are opt-in."""
from datetime import date, timedelta
import os
from pathlib import Path

import pytest

from scripts.check_ccs_mpor_flow_generation import compare, flow_row


def test_gap_window_includes_upper_excludes_lower_and_has_no_t0_or_terminal_window():
    first = date(2020, 1, 1)
    dates = tuple(first + timedelta(days=7 * k) for k in range(4))
    assert flow_row(dates, dates[0]) is None
    assert flow_row(dates, dates[1]) is None
    assert flow_row(dates, dates[1] + timedelta(days=1)) == 1
    assert flow_row(dates, dates[2]) == 1
    assert flow_row(dates, dates[2] + timedelta(days=1)) == 2
    assert flow_row(dates, dates[3]) == 2
    assert flow_row(dates, dates[3] + timedelta(days=1)) is None


def test_source_generated_flow_depths_match_native_mixed_ccs_fixture():
    source = os.environ.get("INGOT_MPOR_FLOW_GENERATION_SOURCE")
    oracle = os.environ.get("INGOT_MPOR_FLOW_GENERATION_ORACLE")
    if not (source and oracle):
        pytest.skip("provide separate raw source XML and native stored-flow cube")
    receipt = compare(Path(source), Path(oracle))
    assert receipt["signed_flow_cells"] == 5808
    assert receipt["nonzero_flow_cells"] == 196
    assert receipt["unequal_flow_cells"] == 0, receipt["first_flow_differences"]
