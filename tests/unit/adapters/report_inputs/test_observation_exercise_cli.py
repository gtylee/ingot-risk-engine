"""Original exercise CLI selects source capability and never overclaims partial reports."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.original_cli_reports import (
    build_original_cli_reports, select_original_cli_capability,
)
from ingot.adapters.report_inputs import exposure_observation_exercise_cli as report_cli
from ingot.cli import main


@pytest.fixture
def source(tmp_path):
    folder = tmp_path / "Input"
    folder.mkdir()
    portfolio = folder / "positions.xml"
    portfolio.write_text('''<Portfolio>
      <Trade id="option"><TradeType>Swaption</TradeType></Trade>
      <Trade id="callable"><TradeType>CallableSwap</TradeType></Trade>
      <Trade id="unsupported"><TradeType>Swaption</TradeType></Trade>
    </Portfolio>''')
    path = folder / "renamed.xml"
    path.write_text('''<ORE><Setup>
      <Parameter name="inputPath">Input</Parameter>
      <Parameter name="outputPath">Published</Parameter>
      <Parameter name="portfolioFile">positions.xml</Parameter>
    </Setup><Analytics>
      <Analytic type="npv"><Parameter name="active">Y</Parameter>
        <Parameter name="baseCurrency">GBP</Parameter>
        <Parameter name="outputFileName">prices.csv</Parameter>
        <Parameter name="additionalResults">Y</Parameter>
      </Analytic>
      <Analytic type="cashflow"><Parameter name="active">Y</Parameter>
        <Parameter name="outputFileName">payments.csv</Parameter></Analytic>
      <Analytic type="simulation"><Parameter name="active">Y</Parameter>
        <Parameter name="cubeFile">paths.csv.gz</Parameter>
        <Parameter name="aggregationScenarioDataFileName">factors.csv.gz</Parameter>
      </Analytic>
      <Analytic type="xva"><Parameter name="active">Y</Parameter>
        <Parameter name="cubeFile">paths.csv.gz</Parameter>
        <Parameter name="scenarioFile">factors.csv.gz</Parameter>
        <Parameter name="rawCubeOutputFile">trade_marks.csv</Parameter>
        <Parameter name="netCubeOutputFile">net_marks.csv</Parameter>
        <Parameter name="exposureProfiles">Y</Parameter>
        <Parameter name="exposureProfilesByTrade">Y</Parameter>
      </Analytic></Analytics></ORE>''')
    return path


def _install_scope(monkeypatch):
    def compute(path):
        return SimpleNamespace(
            source_sha256={"oreXml": sha256(path.read_bytes()).hexdigest()},
            excluded={"unsupported": "unsupported source settlement"},
            complete_netting_sets=("complete",),
            source_netting_sets=("complete", "incomplete"),
            assignments=SimpleNamespace(trade_ids=("option", "callable")),
            numeraires=SimpleNamespace(path_ids=(0,1)), dates=(0,1,2),
        )

    monkeypatch.setattr(report_cli, "build_observation_exercise_exposure", compute)
    monkeypatch.setattr(report_cli, "render_observation_exercise_scoped_reports", lambda _: {
        "rawcube_observation_scoped.csv": "computed raw trade marks",
        "netcube_observation_scoped.csv": "computed complete net marks",
        "exposure_trade_option_observation_scoped.csv": "computed exposure",
        "exposure_trade_callable_observation_scoped.csv": "computed exposure",
        "exposure_nettingset_complete_observation_scoped.csv": "complete set",
        "xva_observation_scoped.csv": "computed unilateral CVA",
        "observation_exercise_coverage.json": "{}",
    })


def test_source_capability_and_cli_partial_publication_use_configured_names(source, monkeypatch, capsys):
    assert select_original_cli_capability(source) == "exposure_observation_exercise"
    _install_scope(monkeypatch)
    assert main([str(source)]) == 255
    output = source.parent.parent / "Published"
    manifest = json.loads((output / "ingot_original_report_manifest.json").read_text())
    assert manifest["capability"] == "exposure_observation_exercise"
    assert manifest["complete"] is False
    assert manifest["error"] is None
    assert set(manifest["computed_report_files"]) == {
        "trade_marks_observation_scoped.csv", "net_marks_observation_scoped.csv",
        "exposure_trade_option_observation_scoped.csv",
        "exposure_trade_callable_observation_scoped.csv",
        "exposure_nettingset_complete_observation_scoped.csv",
        "xva_observation_scoped.csv", "observation_exercise_coverage.json",
    }
    assert all(not (output / name).exists() for name in (
        "trade_marks.csv", "net_marks.csv", "xva.csv", "prices.csv", "payments.csv",
        "paths.csv.gz", "factors.csv.gz", "exposure_nettingset_incomplete.csv"))
    artifact = next(a for a in manifest["artifacts"] if a["name"] == "observation_exercise")
    assert artifact["excluded_trades"] == {"unsupported": "unsupported source settlement"}
    assert artifact["complete_netting_sets"] == ["complete"]
    assert artifact["omitted_incomplete_netting_sets"] == ["incomplete"]
    assert artifact["path_count"] == 2 and artifact["observation_count"] == 3
    assert "Original request remains incomplete" in capsys.readouterr().out


def test_disabled_profiles_are_not_published(source, monkeypatch):
    root = ET.parse(source)
    xva = root.find("./Analytics/Analytic[@type='xva']")
    xva.find("Parameter[@name='exposureProfiles']").text = "N"
    xva.find("Parameter[@name='exposureProfilesByTrade']").text = "N"
    root.write(source)
    _install_scope(monkeypatch)
    bundle = build_original_cli_reports(source, select_original_cli_capability(source))
    assert bundle.error is None
    assert not any(name.startswith("exposure_") for name in bundle.reports)
    assert "xva_observation_scoped.csv" in bundle.reports


@pytest.mark.parametrize("parameter,bad_value", [
    ("rawCubeOutputFile", "../escape.csv"),
    ("cubeFile", "other.csv.gz"),
    ("exposureProfiles", "maybe"),
])
def test_bad_source_report_selection_fails_before_valuation(source, monkeypatch, parameter, bad_value):
    root = ET.parse(source)
    root.find(f"./Analytics/Analytic[@type='xva']/Parameter[@name='{parameter}']").text = bad_value
    root.write(source)

    def reject(_):
        pytest.fail("malformed source must be rejected before computing paths")

    monkeypatch.setattr(report_cli, "build_observation_exercise_exposure", reject)
    bundle = build_original_cli_reports(source, select_original_cli_capability(source))
    assert bundle.error and not bundle.complete and not bundle.reports


def test_without_xva_or_with_nonrepresented_product_not_routed(source):
    root = ET.parse(source)
    root.find("./Analytics/Analytic[@type='xva']/Parameter[@name='active']").text = "N"
    root.write(source)
    assert select_original_cli_capability(source) is None
    root.find("./Analytics/Analytic[@type='xva']/Parameter[@name='active']").text = "Y"
    root.write(source)
    portfolio = source.parent / "positions.xml"
    tree = ET.parse(portfolio)
    tree.find("./Trade[@id='unsupported']/TradeType").text = "EquityOption"
    tree.write(portfolio)
    assert select_original_cli_capability(source) is None
