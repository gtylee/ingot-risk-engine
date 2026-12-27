"""Native differential for file selection on the bounded CCS XVA CLI."""
from pathlib import Path
from xml.etree import ElementTree as ET
import os
import shutil
import subprocess
import sys

import pytest


@pytest.mark.parametrize(("net", "trade", "want_net", "want_trade"), [
    (None, None, True, True),
    ("YES", "YES", True, True),
    ("N", "N", False, False),
    ("Y", "N", True, False),
    ("N", "Y", False, True),
])
def test_ccs_exposure_flags_match_native_files(tmp_path, net, trade, want_net, want_trade):
    source = os.environ.get("INGOT_SAVED_CCS_PRODUCER")
    ore = os.environ.get("INGOT_STANDALONE_CCS_ORE_BIN")
    if not (source and ore):
        pytest.skip("set paths to the pinned native CCS producer and ORE executable")
    results = {}
    for name, command in (("ore", [ore]), ("ingot", [sys.executable, "-m", "ingot"])):
        examples = tmp_path / name / "Examples"
        for directory in ("Input", "Case/Input"):
            shutil.copytree(Path(source) / directory, examples / directory)
        case = examples / "Case"
        run = case / "Input/ore.xml"
        xml = ET.parse(run)
        analytic = xml.find("Analytics/Analytic[@type='xva']")
        for key, token in (("exposureProfiles", net), ("exposureProfilesByTrade", trade)):
            field = analytic.find(f"Parameter[@name='{key}']")
            if token is None:
                analytic.remove(field)
            else:
                field.text = token
        xml.write(run, encoding="unicode")
        raw = run.read_bytes()
        result = subprocess.run(
            [*command, "Input/ore.xml"], cwd=case, capture_output=True, text=True, timeout=90,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        if name == "ore":
            assert "ORE done." in result.stdout
        assert run.read_bytes() == raw
        output = case / "Output"
        prefixes = ("exposure_nettingset_", "colva_nettingset_", "cva_sensitivity_nettingset_")
        net_names = {p.name for p in output.iterdir() if p.name.startswith(prefixes)}
        trade_names = {p.name for p in output.glob("exposure_trade_*.csv")}
        assert len(net_names) == (3 if want_net else 0)
        assert len(trade_names) == (3 if want_trade else 0)
        assert all((output / cube).is_file() for cube in ("rawcube.csv", "netcube.csv"))
        results[name] = {x: (output / x).read_bytes() for x in (
            net_names | trade_names | {"xva.csv"})}
    assert results["ore"] == results["ingot"]
