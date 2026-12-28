"""Build ActualDate closeouts from original XML, with independent ORE at the same inputs."""
from collections import defaultdict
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
from ingot.adapters.original_cli_publisher import MANIFEST_FILENAME
from ingot.adapters.report_inputs.exposure_ccs_actual_date_transport import build_paired_actual_date_transport
from ingot.conventions.calendar_adjustments import _isolated_cli_calendar_worker
from ingot.errors import UnsupportedInputError
from ingot.ore_definitions.simulation_artifacts import read_ore_npv_cube, read_ore_aggregation_scenario_data


_CUBE = "cube.csv.gz"
_SCENARIOS = "scenariodata.csv.gz"


@pytest.mark.parametrize("fixture,artifact", [("ActualPairBoth", "paired_actual_date_xva"),
                                             ("StickyPairNone", "paired_sticky_date_xva")])
def test_source_paired_actual_date_cli_matches_native_and_replays(tmp_path, fixture, artifact):
    source = os.environ.get("INGOT_CCS_NOLAG_BASE_ORACLE")
    executable = os.environ.get("INGOT_STANDALONE_CCS_ORE_BIN")
    if not (source and executable):
        pytest.skip("provide the pinned ActualDate paired source and ORE executable")
    original = Path(source) / fixture / "Examples"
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
    one_pass = subprocess.run((sys.executable, "-m", "ingot", "Input/pilot.xml"), cwd=ingot,
                              capture_output=True, text=True, timeout=90)
    assert one_pass.returncode == 0, one_pass.stdout + one_pass.stderr
    receipt = json.loads((output / MANIFEST_FILENAME).read_bytes())
    assert receipt["complete"]
    producer_id = receipt["generation_id"]
    one_pass_xva = next(row for row in receipt["artifacts"] if row["name"] == artifact)
    assert len(one_pass_xva["output_files"]) == 9
    assert "producer_generation_id" not in one_pass_xva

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

    for name in ("npv.csv", *one_pass_xva["output_files"]):
        _assert_native_report(output, native_output, name)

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
        _assert_native_report(output, native_output, name)
    assert before == {name: (output / name).read_bytes() for name in before}

    if fixture == "StickyPairNone":
        return

    # Other ActualDate payment modes need signed flows.
    simulation = tree.find("./Analytics/Analytic[@type='simulation']")
    simulation.find("./Parameter[@name='active']").text = "Y"
    tree.find("./Analytics/Analytic[@type='xva']/Parameter[@name='mporCashFlowMode']").text = "NonePay"
    tree.find("Analytics").append(ET.parse(ore / "Input/pilot.xml").find("./Analytics/Analytic[@type='npv']"))
    tree.write(entry)
    protected = {path.name: path.read_bytes() for path in output.iterdir() if path.is_file()}
    with _isolated_cli_calendar_worker(), exposure_calendar_preflight(entry, "exposure_ccs_original"):
        with pytest.raises(UnsupportedInputError, match="requires stored signed flows"):
            build_paired_actual_date_transport(entry)
    rejected = subprocess.run((sys.executable, "-m", "ingot", "Input/pilot.xml"), cwd=ingot,
                              capture_output=True, text=True, timeout=90)
    assert rejected.returncode != 0
    assert "requires stored signed flows" in rejected.stdout + rejected.stderr
    assert protected == {path.name: path.read_bytes() for path in output.iterdir() if path.is_file()}

    # No transport output configured: XVA still consumes the same in-memory run.
    tree.find("./Analytics/Analytic[@type='xva']/Parameter[@name='mporCashFlowMode']").text = "BothPay"
    for kind, keys in (
        ("simulation", ("cubeFile", "aggregationScenarioDataFileName")),
        ("xva", ("cubeFile", "scenarioFile")),
    ):
        analytic = tree.find(f"./Analytics/Analytic[@type='{kind}']")
        for key in keys:
            analytic.remove(analytic.find(f"./Parameter[@name='{key}']"))
    tree.find("./Setup/Parameter[@name='outputPath']").text = "NoTransports"
    tree.write(entry)
    no_transports = subprocess.run((sys.executable, "-m", "ingot", "Input/pilot.xml"), cwd=ingot,
                                   capture_output=True, text=True, timeout=90)
    assert no_transports.returncode == 0, no_transports.stdout + no_transports.stderr
    no_transport_output = ingot / "NoTransports"
    assert not (no_transport_output / _CUBE).exists() and not (no_transport_output / _SCENARIOS).exists()
    for name in ("npv.csv", *reports):
        _assert_native_report(no_transport_output, native_output, name)


def _assert_native_report(output, native_output, name):
    actual, expected = ((directory / name).read_bytes() for directory in (output, native_output))
    if name == "rawcube.csv":
        def rows_by_trade(data):
            header, *lines = data.splitlines()
            by_trade = defaultdict(list)
            # The three fixture trade IDs contain no commas. Preserve every
            # byte and the row order within each trade.
            for line in lines:
                by_trade[line.split(b",", 1)[0]].append(line)
            return header, dict(by_trade)

        assert rows_by_trade(actual) == rows_by_trade(expected), name
    else:
        assert actual == expected, name

@pytest.mark.parametrize(("payment", "coupon_reset_holdout"), [
    ("BothPay", False), ("NonePay", False), ("WePay", False), ("TheyPay", False),
    ("NonePay", True),
], ids=["BothPay", "NonePay", "WePay", "TheyPay", "coupon-reset-holdout"])
def test_source_paired_actual_date_signed_depths_match_fresh_native(tmp_path, payment, coupon_reset_holdout):
    source = os.environ.get(
        "INGOT_CCS_NOLAG_BASE_ORACLE" if coupon_reset_holdout else "INGOT_CCS_NOLAG_FLOWS_ORACLE")
    executable = os.environ.get("INGOT_STANDALONE_CCS_ORE_BIN")
    if not (source and executable):
        pytest.skip("provide the pinned paired signed source and native ORE executable")
    original = Path(source) / ("ActualPairBoth" if coupon_reset_holdout else payment) / "Examples"
    cases = []
    for variant in ("ingot", "ore"):
        root = tmp_path / variant / "Examples"
        (root / "Case").mkdir(parents=True)
        shutil.copytree(original / "Input", root / "Input")
        case = root / "Case"
        shutil.copytree(original / "Case/Input", case / "Input")
        entry = case / "Input/pilot.xml"
        tree = ET.parse(entry)
        if coupon_reset_holdout:
            # Put the original first coupon/reset payments in the first
            # union-index gap instead of engineering a shortened principal leg.
            tree.find("./Analytics/Analytic[@type='simulation']/Parameter[@name='storeFlows']").text = "Y"
            tree.find("./Analytics/Analytic[@type='xva']/Parameter[@name='mporCashFlowMode']").text = payment
            simulation_file = case / "Input/simulation_ccs.xml"
            simulation = ET.parse(simulation_file)
            simulation.find("./Parameters/Grid").text = "32,25W"
            simulation.write(simulation_file)
        analytic = ET.SubElement(tree.find("Analytics"), "Analytic", type="npv")
        for key, value in (("active", "Y"), ("baseCurrency", "EUR"), ("outputFileName", "npv.csv")):
            ET.SubElement(analytic, "Parameter", name=key).text = value
        tree.write(entry)
        assert not (case / "Output").exists()
        cases.append(case)
    ingot, ore = cases
    assert (ingot / "Input/pilot.xml").read_bytes() == (ore / "Input/pilot.xml").read_bytes()
    expected = subprocess.run((executable, "Input/pilot.xml"), cwd=ore,
                              capture_output=True, text=True, timeout=90)
    assert expected.returncode == 0 and "ORE done." in expected.stdout, expected.stdout + expected.stderr
    one_pass = subprocess.run((sys.executable, "-m", "ingot", "Input/pilot.xml"), cwd=ingot,
                              capture_output=True, text=True, timeout=90)
    assert one_pass.returncode == 0, one_pass.stdout + one_pass.stderr
    output, native_output = ingot / "Output", ore / "Output"
    actual, native = [read_ore_npv_cube(path / _CUBE) for path in (output, native_output)]
    assert (actual.dates, actual.samples, actual.depth) == (native.dates, native.samples, 4)
    assert actual.store_flows and not actual.uses_double_precision
    ids = [native.ids.index(t) for t in actual.ids]
    assert np.count_nonzero(native.values[..., 2]) and np.count_nonzero(native.values[..., 3])
    if coupon_reset_holdout:
        assert np.all(np.any(native.values[..., 2:] != 0, axis=(1, 2, 3)))
        assert np.any(np.ptp(native.values[..., 2:], axis=2) != 0)
    np.testing.assert_array_equal(actual.t0_values, native.t0_values[ids])
    np.testing.assert_array_equal(actual.values, native.values[ids])
    receipt = json.loads((output / MANIFEST_FILENAME).read_bytes())
    assert receipt["complete"]
    reports = next(row for row in receipt["artifacts"] if row["name"] == "paired_actual_date_xva")["output_files"]
    assert len(reports) == 9
    for name in ("npv.csv", *reports):
        _assert_native_report(output, native_output, name)
