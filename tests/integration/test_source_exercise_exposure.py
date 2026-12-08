"""Opt-in raw-only source-calibrated exercise/linear subset diagnostic."""

from tests.fixtures.test_source_roots import NATIVE_ROOT
import os
from pathlib import Path
from datetime import date

import numpy as np
import pytest

from ingot.adapters.scenario_inputs.exposure_exercise_source import build_source_exercise_exposure


@pytest.mark.skipif(os.environ.get("INGOT_EXERCISE_SOURCE") != "1",
                    reason="set INGOT_EXERCISE_SOURCE=1 to run original source-calibrated exercise diagnostic")
def test_original_source_exercise_exposure_and_cva():
    ore = Path(os.environ.get("INGOT_ORE_EXAMPLES", NATIVE_ROOT / 'Examples'))
    result = build_source_exercise_exposure(ore/"Exposure/Input/ore_swaption.xml",
                                           training_count=128, evaluation_count=128)
    assert len(result.observation_dates) == 82
    assert len(result.event_dates) == 349
    assert result.calibration_targets == 79
    assert set(result.observation_dates) <= set(result.event_dates)
    assert set(result.option_values) == {"EuropeanSwaptionPhysical", "EuropeanSwaptionPhysicalPremium",
        "BermudanSwaptionPhysical", "Swaption", "CallableSwap"}
    assert set(result.marks) == set(result.option_values) | {"ForwardSwap", "Swap", "ShortSwap"}
    assert set(result.excluded) == {"EuropeanSwaptionCash", "EuropeanSwaptionCashPremium",
        "BermudanSwaptionCash", "AmericanSwaptionCash", "AmericanSwaptionPhysical"}
    assert result.complete_netting_sets == ("CPTY_B",)
    assert all(option.independent_policy for option in result.option_values.values())
    assert set(result.option_values["BermudanSwaptionPhysical"].exercise_event_by_path) >= {-1, 0, 1}
    # Native CallableSwap is the source live Swap plus its short physical option.
    np.testing.assert_allclose(result.marks["CallableSwap"], result.marks["Swap"] + result.marks["Swaption"],
                               rtol=0, atol=1e-7)
    np.testing.assert_allclose(result.paid_cashflows["CallableSwap"],
        result.paid_cashflows["Swap"] + result.paid_cashflows["Swaption"], rtol=0, atol=1e-9)
    # The upfront premium is independent of whether the holder ultimately exercises.
    premium = result.paid_cashflows["EuropeanSwaptionPhysicalPremium"] - result.paid_cashflows["EuropeanSwaptionPhysical"]
    row = result.event_dates.index(date(2026, 3, 1))
    np.testing.assert_allclose(premium[row], -1_090_000, rtol=0, atol=1e-9)
    assert np.count_nonzero(premium[:, 0]) == 1
    assert result.adjustments["CPTY_B"].cva > 0
    assert result.adjustments["CPTY_B"].dva == 0
    assert result.event_numeraires.dates == result.event_dates
    assert result.numeraires.dates == result.observation_dates
    assert "independent" in result.scope
