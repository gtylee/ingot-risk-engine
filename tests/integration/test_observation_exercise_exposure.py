"""Opt-in source-grid European and callable exercise diagnostic."""
import os
from bisect import bisect_left
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from ingot.adapters.scenario_inputs.exposure_observation_exercise import build_observation_exercise_exposure


@pytest.mark.skipif(os.environ.get("INGOT_EXERCISE_SOURCE") != "1",
                    reason="set INGOT_EXERCISE_SOURCE=1 to run original source-calibrated exercise diagnostic")
def test_original_observation_grid_physical_european_and_cva():
    ore = Path(os.environ.get("INGOT_ORE_EXAMPLES", Path.home()/"Documents/Engine/Examples"))
    result = build_observation_exercise_exposure(ore/"Exposure/Input/ore_swaption.xml", path_count=128)
    assert len(result.dates) == 82
    assert set(result.exercises) == {"EuropeanSwaptionPhysical", "EuropeanSwaptionPhysicalPremium",
                                    "Swaption", "CallableSwap"}
    assert set(result.marks) == set(result.exercises) | {"ForwardSwap", "Swap", "ShortSwap"}
    assert set(result.excluded) == {"EuropeanSwaptionCash", "EuropeanSwaptionCashPremium",
        "BermudanSwaptionCash", "BermudanSwaptionPhysical", "AmericanSwaptionCash", "AmericanSwaptionPhysical"}
    assert result.complete_netting_sets == ("CPTY_B",)
    for exercise in result.exercises.values():
        assert exercise.effective_dates == tuple(
            result.dates[bisect_left(result.dates, notice)] for notice in exercise.notice_dates)
        assert len(exercise.exercise_event_by_path) == 128
        assert exercise.marks.shape == (82, 128)
    np.testing.assert_allclose(result.marks["CallableSwap"],
                               result.marks["Swap"] + result.marks["Swaption"], atol=1e-7, rtol=0)
    assert result.exercises["EuropeanSwaptionPhysical"].effective_dates == (date(2026, 5, 5),)
    assert set(result.exercises["EuropeanSwaptionPhysical"].exercise_event_by_path) == {-1, 0}
    assert result.adjustments["CPTY_B"].cva == pytest.approx(6149.52515, abs=.02)
    assert result.adjustments["CPTY_B"].dva == 0
    assert result.numeraires.dates == result.dates
    assert "native_observation" in result.scope
