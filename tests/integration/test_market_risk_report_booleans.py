"""Real mixed MarketRisk entrypoints, exact ORE sensitivity switches."""
from pathlib import Path
import json
import shutil
from xml.etree import ElementTree as ET

import pytest

from ingot.cli import main
from ingot.engine import run
from tests.fixtures.test_source_roots import NATIVE_EXAMPLES


def _stage(tmp_path):
    source_input = NATIVE_EXAMPLES / "MarketRisk/Input"
    if not (source_input / "ore_sensi.xml").exists():
        pytest.skip("pinned native MarketRisk source unavailable")
    examples = tmp_path / "Examples"
    shutil.copytree(NATIVE_EXAMPLES / "Input", examples / "Input")
    path = examples / "MarketRisk/Input"
    shutil.copytree(source_input, path)
    source = path / "ore_sensi.xml"
    portfolios = path / "portfolio_parsensi.xml"
    tree = ET.parse(portfolios)
    ids = {"SWAP_EUR", "FXFWD_EURUSD_10Y", "EquityOption1"}
    for trade in list(tree.getroot()):
        if trade.get("id") not in ids:
            tree.getroot().remove(trade)
    assert {trade.get("id") for trade in tree.getroot()} == ids
    tree.write(portfolios)
    return source


def _write(source, tree, active, par):
    sensitivity = tree.find("./Analytics/Analytic[@type='sensitivity']")
    sensitivity.find("./Parameter[@name='active']").text = active
    sensitivity.find("./Parameter[@name='parSensitivity']").text = par
    tree.write(source)


def _files(output):
    return {path.name: path.read_bytes() for path in output.glob("*.csv")}


def test_mixed_risk_native_aliases_match_financial_csvs_and_refuse_invalid_before_publication(tmp_path):
    source = _stage(tmp_path)
    tree = ET.parse(source)
    output = source.parent.parent / tree.findtext("./Setup/Parameter[@name='outputPath']")
    _write(source, tree, "Y", "Y")
    assert main([str(source)]) == 255
    manifest_path = output / "ingot_original_report_manifest.json"
    baseline_manifest = json.loads(manifest_path.read_text())
    assert baseline_manifest["capability"] == "market_risk_sensitivity"
    assert baseline_manifest["complete"] is False
    baseline = _files(output)
    required = {"npv.csv", "flows.csv", "sensitivity.csv", "parsensitivity.csv"}
    assert required <= baseline.keys()

    _write(source, tree, "YES", "1")
    assert main([str(source)]) == 255
    alias_manifest = json.loads(manifest_path.read_text())
    assert alias_manifest["capability"] == baseline_manifest["capability"]
    assert alias_manifest["complete"] == baseline_manifest["complete"]
    assert alias_manifest["computed_report_files"] == baseline_manifest["computed_report_files"]
    assert _files(output) == baseline

    # Python entrypoint uses the same resolved source/report route.
    result = run(source)
    assert not result["ordinary_request_complete"]
    assert _files(output) == baseline

    previous = {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}
    for active, par in (("y", "Y"), ("Y", "yes")):
        _write(source, tree, active, par)
        assert main([str(source)]) == 255
        assert {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()} == previous
        with pytest.raises(ValueError, match="pinned ORE boolean token"):
            run(source)
        assert {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()} == previous
