"""Opt-in mutation after initial market identity check must fail closed."""
from __future__ import annotations

from tests.fixtures.test_source_roots import NATIVE_ROOT

import os
from pathlib import Path
import shutil

import pytest

from ingot.adapters.scenario_inputs import exposure_observation_exercise_builder as source_adapter


@pytest.mark.skipif(os.environ.get("INGOT_EXERCISE_RACE") != "1",
                    reason="set INGOT_EXERCISE_RACE=1 for the raw-source race regression")
def test_changed_simulation_decay_after_initial_source_check(tmp_path, monkeypatch):
    examples = Path(os.environ.get("INGOT_ORE_EXAMPLES", NATIVE_ROOT / 'Examples'))
    if not (examples / "Exposure/Input/ore_swaption.xml").exists():
        pytest.skip("raw ORE source unavailable")
    target = tmp_path / "Examples"
    shutil.copytree(examples / "Input", target / "Input")
    shutil.copytree(examples / "Exposure/Input", target / "Exposure/Input")
    entrypoint = target / "Exposure/Input/ore_swaption.xml"
    simulation = entrypoint.with_name("simulation.xml")
    original = source_adapter._volatility_inputs

    def mutate(assembly, currency):
        result = original(assembly, currency)
        raw = simulation.read_bytes()
        changed = raw.replace(b"ForwardVariance", b"ConstantVariance", 1)
        if raw == changed:
            changed = raw.replace(b"ConstantVariance", b"ForwardVariance", 1)
        assert changed != raw
        simulation.write_bytes(changed)
        return result

    monkeypatch.setattr(source_adapter, "_volatility_inputs", mutate)
    with pytest.raises(ValueError, match="simulation source changed"):
        source_adapter.build_observation_exercise_exposure(entrypoint, path_count=4)
    assert not (target / "Exposure/Output").exists()
