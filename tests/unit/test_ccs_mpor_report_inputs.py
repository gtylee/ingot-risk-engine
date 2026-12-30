"""The shared source/replay seam must preserve native storage and deflation."""
from datetime import date

import numpy as np
import pytest

from ingot.adapters.report_inputs.exposure_ccs_mpor_reports import bind_paired_closeout
from ingot.errors import UnsupportedInputError
from ingot.exposure.kernels import DiscountedMarkCube, TradeMarkCube, NettingAssignments
from ingot.exposure.array_storage import NativeStoredFloat32Array
from ingot.exposure.native_paired_closeout import NativeRawCloseoutCube
from ingot.reports.ore_cube import stream_ore_paired_raw_cube, stream_ore_serialized_cube
from ingot.ore_definitions.simulation_artifacts import OreAggregationScenarioData
from ingot.scenario_identity import ScenarioIdentity


def test_paired_closeout_uses_same_row_default_numeraire_at_float64_precision():
    dates = (date(2026, 1, 5), date(2026, 2, 5), date(2026, 3, 5))
    paths = (0, 1)
    clock = "Actual/Actual (ISDA)"
    identity = ScenarioIdentity("paired", "GBP", "GBP", "LGM", dates[0], clock, paths)
    axes = ("GBP", clock, paths, identity)
    stored_default = DiscountedMarkCube(
        ("trade",), dates, np.asarray([[[7, 900, 1200], [7, 800, 1300]]], dtype=np.float32), *axes)
    stored_raw = np.asarray(
        [[[7, 1_234_567.7, -1_111_111.2], [7, 2_345_678.3, -2_222_222.3]]], dtype=np.float32)
    raw = TradeMarkCube(("trade",), dates, stored_raw, *axes)
    scenario_values = np.asarray([[[0.012, 1.234567], [0.019, 1.876543]],
                                  [[0.023, 1.618033], [0.029, 2.321321]]])
    scenario = OreAggregationScenarioData(2, 2, ((0, "GBP-SONIA"), (2, "")), scenario_values, 8)
    closeout = bind_paired_closeout(stored_default, raw, scenario)
    compact = NativeRawCloseoutCube(("trade",), dates,
        NativeStoredFloat32Array.from_values(stored_raw, stored_raw.shape, name="native raw closeout"), *axes)
    compact_deflated = bind_paired_closeout(stored_default, compact, scenario)
    np.testing.assert_array_equal(compact_deflated.values.array, closeout.values.array)
    assignments = NettingAssignments(("trade",), ("net",))
    for render in (
            lambda mark: stream_ore_paired_raw_cube(stored_default, mark, assignments, native_ties=True),
            lambda mark: stream_ore_serialized_cube(stored_default, scenario_generator_xml="<Simulation/>",
                                                   closeout_raw_cube=mark)):
        assert b"".join(render(compact).iter_bytes()) == b"".join(render(raw).iter_bytes())
    expected = stored_raw.astype(np.float64)
    expected[..., 1:] /= scenario_values[..., 1].T[None, ...]
    np.testing.assert_array_equal(closeout.values.array, expected)
    assert np.any(expected != expected.astype(np.float32))
    assert closeout.identity == stored_default.identity

    invalid = scenario_values.copy()
    invalid[0, 1, 1] = 0
    invalid_scenario = OreAggregationScenarioData(2, 2, scenario.keys, invalid, 8)
    with pytest.raises(UnsupportedInputError, match="numeraires"):
        bind_paired_closeout(stored_default, raw, invalid_scenario)

    wrong_raw = TradeMarkCube(("other",), dates, stored_raw, *axes)
    with pytest.raises(UnsupportedInputError, match="coordinates differ"):
        bind_paired_closeout(stored_default, wrong_raw, scenario)


def test_paired_actual_cashflow_uses_union_ordinal_not_each_closeout_interval():
    from ingot.adapters.scenario_inputs.exposure_ccs_mpor_flows import paired_actual_flow_row
    from ingot.ore_definitions.types import CloseOutGrid, PeriodSpec

    def day(n):
        return date(2026, 1, n)

    vals, closes = (day(5), day(12), day(19)), (day(9), day(16), day(23))
    union = tuple(sorted((*vals, *closes)))
    grid = CloseOutGrid(PeriodSpec(2, "W", "2W"), "ActualDate", vals, closes, union,
                        tuple(d in vals for d in union), tuple(d in closes for d in union),
                        tuple(zip(vals, closes, strict=True)))
    assert paired_actual_flow_row(grid, day(5)) is None  # exclusive lower endpoint
    assert paired_actual_flow_row(grid, day(7)) == 1
    assert paired_actual_flow_row(grid, day(9)) == 1  # inclusive upper endpoint
    assert paired_actual_flow_row(grid, day(10)) is None
    assert paired_actual_flow_row(grid, day(13)) is None  # second window is empty
    assert paired_actual_flow_row(grid, day(23)) is None

    # A final default row may still have a native flow when valuation dates
    # form a prefix of the union. There is no blanket terminal zero rule.
    vals, closes = (day(5), day(6)), (day(19), day(20))
    union = (*vals, *closes)
    grid = CloseOutGrid(PeriodSpec(2, "W", "2W"), "ActualDate", vals, closes, union,
                        (True, True, False, False), (False, False, True, True),
                        tuple(zip(vals, closes, strict=True)))
    assert paired_actual_flow_row(grid, day(6)) == 1
    assert paired_actual_flow_row(grid, day(19)) == 2
