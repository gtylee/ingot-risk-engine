from pathlib import Path

import pytest

from ingot.adapters.scenario_inputs.ore_mpor_predecessor import build_ore_mpor_predecessor_run
from ingot.adapters.scenario_inputs.ore_mpor_swaps import build_ore_mpor_predecessor_cubes


@pytest.fixture(scope="session")
def predecessor_run_and_cubes():
    case = (Path(__file__).resolve().parents[4]
            / "tests/fixtures/ore_mpor_predecessor/Examples/ExposureWithCollateral/Input")
    run = build_ore_mpor_predecessor_run(
        case / "ore_mpor.xml", case / "ore.xml", max_fx_sigma=0.5, path_count=4,
    )
    return run, build_ore_mpor_predecessor_cubes(run)
