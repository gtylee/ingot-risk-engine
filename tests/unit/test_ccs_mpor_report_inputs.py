"""The shared source/replay seam must preserve native storage and deflation."""
from datetime import date

import numpy as np
import pytest

from ingot.adapters.report_inputs.exposure_ccs_mpor_reports import bind_paired_closeout
from ingot.errors import UnsupportedInputError
from ingot.exposure.kernels import DiscountedMarkCube, TradeMarkCube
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
