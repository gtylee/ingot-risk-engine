"""Build ActualDate closeouts from original XML, with independent ORE at the same inputs."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from ingot.adapters.exposure_calendar_guard import exposure_calendar_preflight
from ingot.adapters.original_cli_publisher import MANIFEST_FILENAME, MANIFEST_SCHEMA
from ingot.adapters.report_inputs.exposure_ccs_actual_date_transport import build_paired_actual_date_transport
from ingot.conventions.calendar_adjustments import _isolated_cli_calendar_worker
from ingot.errors import UnsupportedInputError
from ingot.ore_definitions.simulation_artifacts import read_ore_npv_cube, read_ore_aggregation_scenario_data
from ingot.reports.publication import publish_report_generation


_CUBE = "cube.csv.gz"
_SCENARIOS = "scenariodata.csv.gz"


def test_source_paired_actual_date_mark_transport_matches_native_and_replays(tmp_path):
    source = os.environ.get("INGOT_CCS_NOLAG_BASE_ORACLE")
    executable = os.environ.get("INGOT_STANDALONE_CCS_ORE_BIN")
    if not (source and executable):
        pytest.skip("provide the pinned ActualDate paired source and ORE executable")
    original = Path(source) / "ActualPairBoth/Examples"
    cases = []
    for variant in ("ingot", "ore"):
        root = tmp_path / variant / "Examples"
        (root / "Case").mkdir(parents=True)
        shutil.copytree(original / "Input", root / "Input")
        case = root / "Case"
        shutil.copytree(original / "Case/Input", case / "Input")
        entry = case / "Input/pilot.xml"
        tree = ET.parse(entry)
        analytic = ET.SubElement(tree.find("Analytics"), "Analytic", type="npv")
        for key, value in (("active", "Y"), ("baseCurrency", "EUR"), ("outputFileName", "npv.csv")):
            ET.SubElement(analytic, "Parameter", name=key).text = value
        tree.write(entry)
        cases.append(case)
    ingot, ore = cases
    entry = ingot / "Input/pilot.xml"
    assert entry.read_bytes() == (ore / "Input/pilot.xml").read_bytes()

    # Generate before native output exists; input tree contains no cubes.
    output = ingot / "Output"
    assert not output.exists() and not (ore / "Output").exists()
    with _isolated_cli_calendar_worker(), exposure_calendar_preflight(entry, "exposure_ccs_original"):
        result = build_paired_actual_date_transport(entry)
        output.mkdir()
        producer_artifacts = [
            {"name": label, "analytic": "simulation", "status": "COMPLETE", "output_files": [name]}
            for label, name in (("scenario_cube", _CUBE), ("aggregation_scenario_data", _SCENARIOS))
        ]
        publish_report_generation(
            {_CUBE: result.trade_cube, _SCENARIOS: result.scenarios}, output,
            manifest_name=MANIFEST_FILENAME, schema=MANIFEST_SCHEMA,
            metadata={"complete": True, "artifacts": producer_artifacts},
        )
    producer_id = json.loads((output / MANIFEST_FILENAME).read_bytes())["generation_id"]
    expected = subprocess.run((executable, "Input/pilot.xml"), cwd=ore,
                              capture_output=True, text=True, timeout=90)
    assert expected.returncode == 0 and "ORE done." in expected.stdout, expected.stdout + expected.stderr
    native_output = ore / "Output"
    actual, native = [read_ore_npv_cube(path / _CUBE) for path in (output, native_output)]
    assert (actual.dates, actual.samples, actual.depth) == (native.dates, native.samples, 2)
    assert not actual.uses_double_precision and not actual.store_flows
    indices = [native.ids.index(t) for t in actual.ids]
    np.testing.assert_array_equal(actual.t0_values, native.t0_values[indices])
    np.testing.assert_array_equal(actual.values, native.values[indices])
    actual_agg, native_agg = [
        read_ore_aggregation_scenario_data(path / _SCENARIOS) for path in (output, native_output)
    ]
    assert actual_agg.keys == native_agg.keys
    np.testing.assert_allclose(actual_agg.values, native_agg.values, atol=1e-9, rtol=0)

    tree = ET.parse(entry)
    tree.find("./Analytics/Analytic[@type='simulation']/Parameter[@name='active']").text = "N"
    tree.find("Analytics").remove(tree.find("./Analytics/Analytic[@type='npv']"))
    tree.write(entry)
    before = {name: (output / name).read_bytes() for name in (_CUBE, _SCENARIOS)}
    replay = subprocess.run((sys.executable, "-m", "ingot", "Input/pilot.xml"), cwd=ingot,
                            capture_output=True, text=True, timeout=90)
    assert replay.returncode == 255 and "published supported raw reports" in replay.stdout
    receipt = json.loads((output / MANIFEST_FILENAME).read_bytes())
    xva = next(row for row in receipt["artifacts"] if row["name"] == "xva")
    assert xva["producer_generation_id"] == producer_id
    reports = xva["output_files"]
    assert len(reports) == 9
    for name in reports:
        actual, expected = ((directory / name).read_bytes() for directory in (output, native_output))
        if name == "rawcube.csv":
            assert sorted(actual.splitlines()) == sorted(expected.splitlines()), name
        else:
            assert actual == expected, name
    assert before == {name: (output / name).read_bytes() for name in before}

    # This producer does not yet implement paired signed-flow transport.
    simulation = tree.find("./Analytics/Analytic[@type='simulation']")
    simulation.find("./Parameter[@name='active']").text = "Y"
    simulation.find("./Parameter[@name='storeFlows']").text = "Y"
    tree.find("Analytics").append(ET.parse(ore / "Input/pilot.xml").find("./Analytics/Analytic[@type='npv']"))
    tree.write(entry)
    protected = {path.name: path.read_bytes() for path in output.iterdir() if path.is_file()}
    with _isolated_cli_calendar_worker(), exposure_calendar_preflight(entry, "exposure_ccs_original"):
        with pytest.raises(UnsupportedInputError, match="without stored flows"):
            build_paired_actual_date_transport(entry)
    assert protected == {path.name: path.read_bytes() for path in output.iterdir() if path.is_file()}
