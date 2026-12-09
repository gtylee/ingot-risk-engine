"""Source-selected optional native report transport, not reduced economics."""
import json
from xml.etree import ElementTree as ET

from ingot.cli import main
from tests.unit.test_ore_torch_source_cli import _raw_source_case


_DUMPS = {"cube.csv.gz", "scenariodata.csv.gz", "rawcube.csv", "netcube.csv"}
_ORDINARY_OPTIONAL = {"flows.csv", "additional_results.csv"}
_RECEIPTS = {"log.txt", "ingot_original_report_manifest.json"}


def _outputs(output):
    return {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}


def _remove(analytic, name):
    node = analytic.find(f"./Parameter[@name='{name}']")
    assert node is not None
    analytic.remove(node)


def _status(output):
    receipt = json.loads((output / "ingot_original_report_manifest.json").read_text())
    assert receipt["complete"] is True
    return receipt, {row["name"]: row for row in receipt["artifacts"]}


def test_lean_source_omits_transport_but_retains_exact_summary_and_profiles(tmp_path, monkeypatch):
    source, output = _raw_source_case(tmp_path)
    assert main([str(source)]) == 0
    before = _outputs(output)
    assert _DUMPS | _ORDINARY_OPTIONAL <= before.keys()
    assert {"npv.csv", "xva.csv"} <= before.keys()
    assert any(name.startswith("exposure_trade_") for name in before)
    assert any(name.startswith("exposure_nettingset_") for name in before)
    _, full_artifacts = _status(output)
    assert all(full_artifacts[name]["status"] == "COMPLETE" for name in (
        "scenario_cube", "aggregation_scenario_data", "raw_npv_cube", "netting_cube"))

    config = ET.parse(source)
    npv = config.find("./Analytics/Analytic[@type='npv']")
    npv.find("./Parameter[@name='additionalResults']").text = "N"
    cashflow = config.find("./Analytics/Analytic[@type='cashflow']")
    cashflow.find("./Parameter[@name='active']").text = "N"
    sim = config.find("./Analytics/Analytic[@type='simulation']")
    xva = config.find("./Analytics/Analytic[@type='xva']")
    _remove(sim, "cubeFile")
    # ORE's aggregation filename alone is only a name, not a writeCube switch.
    sim.find("./Parameter[@name='aggregationScenarioDataFileName']").text = "scenariodata.csv.gz"
    xva.find("./Parameter[@name='cubeFile']").text = ""
    _remove(xva, "scenarioFile")
    _remove(xva, "rawCubeOutputFile")
    xva.find("./Parameter[@name='netCubeOutputFile']").text = ""
    config.write(source)

    from ingot.adapters.report_inputs import exposure_ccs_manifest as manifest
    with monkeypatch.context() as patch:
        def unexpected_transport(*args, **kwargs):
            raise AssertionError("unrequested cube/scenario serialization must not run")
        patch.setattr(manifest, "stream_lgm_simulation_artifacts", unexpected_transport)
        patch.setattr(manifest, "stream_ore_cube_reports", unexpected_transport)
        assert main([str(source)]) == 0
    lean = _outputs(output)
    # Transactional publication removes only its stale generated files; no
    # previous full cube can be mistaken for an output of the lean run.
    assert lean.keys() == before.keys() - _DUMPS - _ORDINARY_OPTIONAL
    assert all(lean[name] == before[name] for name in lean.keys() - _RECEIPTS)
    receipt, artifacts = _status(output)
    assert set(receipt["requested_analytics"]) == {"npv", "simulation", "xva"}
    for omitted in ("additional_results", "cashflows", "scenario_cube",
                    "aggregation_scenario_data", "raw_npv_cube", "netting_cube"):
        assert artifacts[omitted]["status"] == "NOT_REQUESTED"
        assert artifacts[omitted]["requested"] is False
        assert artifacts[omitted]["output_files"] == []
    assert artifacts["scenario_in_memory"]["status"] == "COMPLETE"
    assert artifacts["scenario_in_memory"]["requested"] is True
    assert artifacts["cva_and_exposure"]["status"] == "COMPLETE"

    # A configured simulation cube enables both sparse cube and scenario data;
    # an empty aggregation name uses ORE's native default filename. Raw/net
    # XVA output selectors are independent of this pair.
    ET.SubElement(sim, "Parameter", name="cubeFile").text = "cube.csv.gz"
    sim.find("./Parameter[@name='aggregationScenarioDataFileName']").text = ""
    xva.find("./Parameter[@name='netCubeOutputFile']").text = "netcube.csv"
    config.write(source)
    assert main([str(source)]) == 0
    partial = _outputs(output)
    assert partial.keys() == lean.keys() | {"cube.csv.gz", "scenariodata.csv.gz", "netcube.csv"}
    assert all(partial[name] == before[name] for name in partial.keys() - _RECEIPTS)
    _, artifacts = _status(output)
    for selected in ("scenario_cube", "aggregation_scenario_data", "netting_cube"):
        assert artifacts[selected]["status"] == "COMPLETE"
    assert artifacts["raw_npv_cube"]["status"] == "NOT_REQUESTED"
