"""Ordinary CCS executes on source XML only; compare to independent ORE reports."""
from datetime import timedelta
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from ingot.ore_definitions.simulation_artifacts import (
    read_ore_aggregation_scenario_data, read_ore_npv_cube,
)


_MODES = {
    "BothPay": b",0.54,30.54,",
    "NonePay": b",998.30,1864.45,",
    "WePay": b",11396.40,22.18,",
    "TheyPay": b",0.35,18918.33,",
}
_FINANCIAL_REPORTS = {
    "xva.csv", "netcube.csv", "rawcube.csv", "colva_nettingset_CPTY_A.csv",
    "cva_sensitivity_nettingset_CPTY_A.csv", "exposure_nettingset_CPTY_A.csv",
    "exposure_trade_Funding-EUR-Hedge.csv", "exposure_trade_Funding-NonReset.csv",
    "exposure_trade_Funding-Reset.csv",
}
_TRANSPORT = {"cube.csv.gz", "scenariodata.csv.gz"}


def test_source_ordinary_cli_generates_and_uses_all_four_mpor_flow_modes(tmp_path):
    source = os.environ.get("INGOT_MPOR_FLOW_GENERATION_SOURCE")
    frozen = os.environ.get("INGOT_MPOR_FLOW_CLI_ORACLE_ROOT")
    if not (source and frozen):
        pytest.skip("provide source-only ordinary CCS fixture and frozen native mode controls")
    source = Path(source).resolve()
    frozen = Path(frozen).resolve()
    examples = tmp_path / "Examples"
    case = examples / "Case"
    shutil.copytree(source.parent, case / "Input")
    shutil.copytree(source.parents[2] / "Input", examples / "Input")
    entry = case / "Input" / source.name
    tree = ET.parse(entry)
    xva = tree.find("./Analytics/Analytic[@type='xva']")
    flag = xva.find("./Parameter[@name='mporCashFlowMode']")
    if flag is None:
        flag = ET.SubElement(xva, "Parameter", name="mporCashFlowMode")
    output = case / "Output"
    cli = (sys.executable, "-m", "ingot", str(Path("Input") / source.name))
    for mode, expected in _MODES.items():
        flag.text = mode
        tree.write(entry)
        assert not output.exists()
        result = subprocess.run(cli, cwd=case, capture_output=True, text=True, timeout=90)
        assert result.returncode == 0, result.stdout + result.stderr
        manifest = json.loads((output / "ingot_original_report_manifest.json").read_text())
        assert manifest["complete"] is True
        assert set(manifest["computed_report_files"]) == _FINANCIAL_REPORTS | _TRANSPORT | {"npv.csv"}
        assert not any(a["name"] == "DVA" and not a["requested"] for a in manifest["artifacts"])
        oracle = frozen / mode / "Examples/Case/Output"
        for name in _FINANCIAL_REPORTS:
            actual = (output / name).read_bytes()
            want = (oracle / name).read_bytes()
            if name == "rawcube.csv":
                assert sorted(actual.splitlines()) == sorted(want.splitlines()), (mode, name)
            else:
                assert actual == want, (mode, name)
        assert expected in (output / "xva.csv").read_bytes().splitlines()[1]
        actual = read_ore_npv_cube(output / "cube.csv.gz")
        want = read_ore_npv_cube(oracle / "cube.csv.gz")
        assert actual.depth == 3 and actual.store_flows and not actual.uses_double_precision
        assert (actual.dates, actual.samples) == (want.dates, want.samples)
        order = [want.ids.index(trade) for trade in actual.ids]
        np.testing.assert_array_equal(actual.values, want.values[order])
        np.testing.assert_array_equal(actual.t0_values, want.t0_values[order])
        actual_data = read_ore_aggregation_scenario_data(output / "scenariodata.csv.gz")
        want_data = read_ore_aggregation_scenario_data(oracle / "scenariodata.csv.gz")
        assert actual_data.keys == want_data.keys
        np.testing.assert_allclose(actual_data.values, want_data.values, rtol=0, atol=1e-9)
        if mode != "TheyPay":
            shutil.rmtree(output)

    snapshot = {name: (output / name).read_bytes() for name in manifest["computed_report_files"]}
    sim = tree.find("./Analytics/Analytic[@type='simulation']")
    store = sim.find("./Parameter[@name='storeFlows']")
    store.text = "N"
    tree.write(entry)
    result = subprocess.run(cli, cwd=case, capture_output=True, text=True, timeout=90)
    assert result.returncode == 255
    assert "MPOR" in result.stdout + result.stderr
    assert snapshot == {name: (output / name).read_bytes() for name in snapshot}

    # Genuine Ingot producer receipt establishes lineage; a replay continues
    # to carry that proof even after replacing the producer's report receipt.
    store.text = "Y"
    sim.find("./Parameter[@name='active']").text = "N"
    tree.find("Analytics").remove(tree.find("./Analytics/Analytic[@type='npv']"))
    tree.write(entry)
    receipt_file = output / "ingot_original_report_manifest.json"
    original_generation = manifest["generation_id"]
    for _ in range(2):
        result = subprocess.run(cli, cwd=case, capture_output=True, text=True, timeout=90)
        assert result.returncode == 255 and "published supported raw reports" in result.stdout
        replay = json.loads(receipt_file.read_text())
        row = next(a for a in replay["artifacts"] if a["name"] == "xva")
        assert row["producer_generation_id"] == original_generation
        assert set(replay["computed_report_files"]) == _FINANCIAL_REPORTS
        assert all((output / name).read_bytes() == snapshot[name] for name in _TRANSPORT)

    # Change only a date label (not the XML grid shape or any coordinate).
    trade_file = output / "cube.csv.gz"
    original_trade = trade_file.read_bytes()
    compressed_trade = original_trade.startswith(b"\x1f\x8b")
    raw_trade = gzip.decompress(original_trade) if compressed_trade else original_trade
    first_date = read_ore_npv_cube(trade_file).dates[0]
    row = re.search(rb"(?m)^# (" + first_date.isoformat().encode() + rb")\r?$", raw_trade)
    assert row is not None
    stale_date = (first_date + timedelta(days=1)).isoformat().encode()
    raw_trade = raw_trade[:row.start(1)] + stale_date + raw_trade[row.end(1):]
    trade_file.write_bytes(gzip.compress(raw_trade, mtime=0) if compressed_trade else raw_trade)
    protected_names = _FINANCIAL_REPORTS | _TRANSPORT | {receipt_file.name}
    protected = {name: (output / name).read_bytes() for name in protected_names}
    result = subprocess.run(cli, cwd=case, capture_output=True, text=True, timeout=90)
    assert result.returncode == 255 and "dates, calendar or clock differ" in result.stdout
    assert protected == {name: (output / name).read_bytes() for name in protected_names}
    trade_file.write_bytes(original_trade)

    # Same dimensions and decoded values, but not the committed byte stream.
    # A native replay without a receipt has no such byte-lineage assertion.
    scenario = output / "scenariodata.csv.gz"
    original = scenario.read_bytes()
    raw = gzip.decompress(original) if original.startswith(b"\x1f\x8b") else original
    altered = gzip.compress(raw, mtime=42)
    assert altered != original
    scenario.write_bytes(altered)
    protected = {name: (output / name).read_bytes()
                 for name in _FINANCIAL_REPORTS | _TRANSPORT | {receipt_file.name}}
    result = subprocess.run(cli, cwd=case, capture_output=True, text=True, timeout=90)
    assert result.returncode == 255 and "differs from recorded Ingot lineage" in result.stdout
    assert protected == {name: (output / name).read_bytes() for name in protected}
