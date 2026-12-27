"""Independent native flow-depth diagnostic; fixture artifacts are opt-in."""
from datetime import date, timedelta
import os
from pathlib import Path

import pytest

from scripts.check_ccs_mpor_flow_generation import compare
from ingot.adapters.scenario_inputs.exposure_ccs_mpor_flows import flow_row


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


def test_flow_depth_artifact_rejects_wrong_identity_or_signed_boundary():
    from dataclasses import replace

    import numpy as np

    from ingot.adapters.scenario_inputs.exposure_ccs_mpor_flows import NativeMporFlowDepths
    from ingot.exposure.array_storage import NativeStoredFloat32Array
    from ingot.exposure.kernels import DiscountedMarkCube
    from ingot.scenario_identity import ScenarioIdentity

    first = date(2020, 1, 1)
    dates = tuple(first + timedelta(days=k) for k in range(3))
    identity = ScenarioIdentity("test", "EUR", "EUR", "LGM", first, "ACT/365F", (0,))
    depth = np.array([[[[0., 0.], [3., -7.], [0., 0.]]]], dtype=np.float32)
    marks = np.zeros((1, 1, 3), dtype=np.float32)
    cube = DiscountedMarkCube(("swap",), dates, NativeStoredFloat32Array.from_values(
        marks, marks.shape, name="test marks"), "EUR", identity.day_counter, (0,), identity)
    artifact = NativeMporFlowDepths(cube.trade_ids, dates, identity, NativeStoredFloat32Array.from_values(
        depth, depth.shape, name="test flows"))
    assert not artifact.bind(cube).flags.writeable
    with pytest.raises(ValueError, match="source axes"):
        artifact.bind(replace(cube, identity=replace(identity, run_id="other")))
    for row, signed in ((0, (3., 0.)), (1, (-3., 0.)), (2, (0., -7.))):
        changed = depth.copy()
        changed[0, 0, row] = signed
        with pytest.raises(ValueError, match="zero boundary rows"):
            replace(artifact, values=NativeStoredFloat32Array.from_values(
                changed, changed.shape, name="bad flows"))


def test_generated_producer_transport_reloads_against_native(tmp_path):
    source = os.environ.get("INGOT_MPOR_FLOW_GENERATION_SOURCE")
    oracle = os.environ.get("INGOT_MPOR_FLOW_GENERATION_ORACLE")
    if not (source and oracle):
        pytest.skip("provide separate raw source XML and native stored-flow cube")
    import numpy as np

    from ingot.adapters.exposure_calendar_guard import exposure_calendar_preflight
    from ingot.adapters.ore_exposure_market import assemble_exposure_market
    from ingot.adapters.report_inputs.exposure_ccs_mpor_producer import stream_ccs_mpor_producer_artifacts
    from ingot.adapters.report_inputs.exposure_ccs_xva import build_original_exposure_ccs_xva
    from ingot.conventions.calendar_adjustments import _isolated_cli_calendar_worker
    from ingot.ore_definitions.simulation_artifacts import (
        read_ore_aggregation_scenario_data, read_ore_npv_cube,
    )

    source = Path(source).resolve()
    with _isolated_cli_calendar_worker(), exposure_calendar_preflight(source, "exposure_ccs_original"):
        assembly = assemble_exposure_market(source)
        run = build_original_exposure_ccs_xva(source, market=assembly)
        cube_report, scenario_report = stream_ccs_mpor_producer_artifacts(assembly, run)
    cube = tmp_path / "candidate-cube.csv.gz"
    scenario = tmp_path / "candidate-scenario.csv.gz"
    cube.write_bytes(b"".join(cube_report.iter_bytes()))
    scenario.write_bytes(b"".join(scenario_report.iter_bytes()))
    received = read_ore_npv_cube(cube)
    reference = read_ore_npv_cube(Path(oracle))
    assert received.depth == 3 and received.store_flows and not received.uses_double_precision
    assert received.dates == reference.dates and received.samples == reference.samples
    order = [reference.ids.index(trade) for trade in received.ids]
    np.testing.assert_array_equal(received.values, reference.values[order])
    np.testing.assert_array_equal(received.t0_values, reference.t0_values[order])
    actual_scenarios = read_ore_aggregation_scenario_data(scenario)
    native_scenarios = read_ore_aggregation_scenario_data(Path(oracle).parent / "scenariodata.csv.gz")
    assert actual_scenarios.keys == native_scenarios.keys
    np.testing.assert_allclose(actual_scenarios.values, native_scenarios.values, rtol=0., atol=1e-9)
