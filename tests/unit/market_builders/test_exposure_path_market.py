"""Original Exposure stochastic market adapters consume resolved role identity."""

from tests.fixtures.test_source_roots import NATIVE_ROOT
from pathlib import Path
from shutil import copy2

import pytest

from ingot.adapters.scenario_inputs.exposure_path_market import build_exposure_path_market
from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.ore_exposure_errors import ExposureMarketAssemblyError
from ingot.adapters.report_inputs.original_curves import inspect_original_curves_report


INPUT = NATIVE_ROOT / 'Examples/Exposure/Input'
_SIMULATION_SHA256 = "bd635f6d82f62494dc23cbc52d561a5165e9d3d656bfd2f3b4b8bc6c4805ed22"


@pytest.mark.parametrize("case", ("fx", "capfloor"))
def test_original_path_market_reuses_selected_source_and_role_bindings(case):
    entrypoint = INPUT / f"ore_{case}.xml"
    if not entrypoint.is_file():
        pytest.skip("pinned original ORE source unavailable")

    assembly = assemble_exposure_market(entrypoint)
    report = inspect_original_curves_report(assembly)
    market = build_exposure_path_market(assembly)
    assert report.request is assembly.curves_request
    assert market.assembly is assembly
    assert market.source_sha256["simulation.xml"] == _SIMULATION_SHA256
    assert market.source_files["simulation.xml"] == assembly.simulation_source.path
    assert assembly.source_files["simulationFile"] == assembly.simulation_source.path
    assert market.fx_decay == "ConstantVariance"
    selected_fx_vol = assembly.roles["pricing"].selector.objects[
        "FxVolatilities"].values["EURUSD"]
    assert market.fx_volatility is assembly.available_fx_volatilities[selected_fx_vol]
    for role_name in ("pricing", "simulation"):
        selected = assembly.roles[role_name].selector
        assert selected.role == role_name
        assert selected.requested_configuration == selected.selected_configuration == "xois_eur"
    assert market.curves["EUR"].reference_date == assembly.asof
    assert market.curves["USD"].reference_date == assembly.asof


def test_reused_path_market_rejects_changed_resolved_conventions(tmp_path):
    entrypoint = INPUT / "ore_capfloor.xml"
    if not entrypoint.is_file():
        pytest.skip("pinned original ORE source unavailable")
    case_input = tmp_path / "Examples" / "Exposure" / "Input"
    shared_input = tmp_path / "Examples" / "Input"
    case_input.mkdir(parents=True)
    shared_input.mkdir(parents=True)
    for name in ("ore_capfloor.xml", "portfolio_capfloor.xml", "simulation.xml"):
        copy2(INPUT / name, case_input / name)
    raw_input = (INPUT / "../../Input").resolve()
    for name in ("curveconfig.xml", "conventions.xml", "market_20160205.txt", "calendaradjustment.xml",
                 "todaysmarket.xml", "fixings_20160205.txt", "pricingengine.xml", "currencies.xml"):
        copy2(raw_input / name, shared_input / name)
    assembly = assemble_exposure_market(case_input / "ore_capfloor.xml")
    convention_file = assembly.source_files["conventionsFile"]
    convention_file.write_bytes(convention_file.read_bytes() + b"\n<!-- changed -->\n")
    with pytest.raises(ExposureMarketAssemblyError, match="source changed: conventionsFile"):
        build_exposure_path_market(assembly)
