"""Real mixed MarketRisk entrypoints, exact ORE sensitivity switches."""
from hashlib import sha256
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
    baseline_scope = json.loads((output / "sensitivity_scope.json").read_text())
    baseline_digest = sha256(source.read_bytes()).hexdigest()
    assert baseline_scope["source_sha256"]["ore_xml"] == baseline_digest
    required = {"npv.csv", "flows.csv", "sensitivity.csv", "parsensitivity.csv"}
    assert required <= baseline.keys()

    _write(source, tree, "YES", "1")
    assert main([str(source)]) == 255
    alias_manifest = json.loads(manifest_path.read_text())
    assert alias_manifest["capability"] == baseline_manifest["capability"]
    assert alias_manifest["complete"] == baseline_manifest["complete"]
    assert alias_manifest["computed_report_files"] == baseline_manifest["computed_report_files"]
    alias = _files(output)
    alias_digest = sha256(source.read_bytes()).hexdigest()
    assert alias_digest != baseline_digest
    assert alias.keys() == baseline.keys()
    # The changed XML really is a different source file, despite identical
    # effective controls. Prove that the *only* coverage CSV change is the
    # verified raw entrypoint hash, not any financial value or coverage row.
    coverage_name = "sensitivity_coverage.csv"
    old_row = f"source,ore_xml,verified,SHA-256 {baseline_digest}\n".encode()
    new_row = f"source,ore_xml,verified,SHA-256 {alias_digest}\n".encode()
    assert baseline[coverage_name].count(old_row) == 1
    assert alias[coverage_name] == baseline[coverage_name].replace(old_row, new_row, 1)
    assert all(alias[name] == baseline[name] for name in baseline if name != coverage_name)
    alias_scope = json.loads((output / "sensitivity_scope.json").read_text())
    baseline_scope["source_sha256"]["ore_xml"] = alias_digest
    assert alias_scope == baseline_scope
    assert alias_manifest["source_entrypoint_sha256"] == alias_digest

    # Python entrypoint uses the same resolved source/report route. Its
    # canonical source is now exactly the alias bytes, not the baseline XML.
    result = run(source)
    assert not result["ordinary_request_complete"]
    assert _files(output) == alias
    assert json.loads((output / "sensitivity_scope.json").read_text()) == alias_scope

    previous = {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}
    for active, par in (("y", "Y"), ("Y", "yes")):
        _write(source, tree, active, par)
        assert main([str(source)]) == 255
        assert {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()} == previous
        with pytest.raises(ValueError, match="pinned ORE boolean token"):
            run(source)
        assert {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()} == previous
