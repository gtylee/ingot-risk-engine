"""Original Exposure stochastic market adapters consume resolved role identity."""
from pathlib import Path

import pytest

from ingot.adapters.scenario_inputs.exposure_path_market import build_exposure_path_market


INPUT = Path("/Users/gordonlee/Documents/Engine/Examples/Exposure/Input")
_SIMULATION_SHA256 = "bd635f6d82f62494dc23cbc52d561a5165e9d3d656bfd2f3b4b8bc6c4805ed22"


@pytest.mark.parametrize("case", ("fx", "capfloor"))
def test_original_path_market_reuses_selected_source_and_role_bindings(case):
    entrypoint = INPUT / f"ore_{case}.xml"
    if not entrypoint.is_file():
        pytest.skip("pinned original ORE source unavailable")

    market = build_exposure_path_market(entrypoint)
    assembly = market.assembly
    assert market.source_sha256["simulation.xml"] == _SIMULATION_SHA256
    assert market.source_files["simulation.xml"] == assembly.simulation_source.path
    assert assembly.source_files["simulationFile"] == assembly.simulation_source.path
    assert market.fx_decay == "ConstantVariance"
    for role_name in ("pricing", "simulation"):
        selected = assembly.roles[role_name].selector
        assert selected.role == role_name
        assert selected.requested_configuration == selected.selected_configuration == "xois_eur"
    assert market.curves["EUR"].reference_date == assembly.asof
    assert market.curves["USD"].reference_date == assembly.asof
