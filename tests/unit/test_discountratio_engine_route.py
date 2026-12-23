from __future__ import annotations

from tests.fixtures.test_source_roots import NATIVE_ROOT

from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

import pytest

from ingot.cli import main
from ingot import engine
from ingot.engine import EngineCapabilityStatus, dispatch_ore_capability


_EXAMPLES = NATIVE_ROOT / 'Examples'
_CURVE_INPUT = _EXAMPLES / "CurveBuilding/Input"
_SHARED_INPUT = _EXAMPLES / "Input"
_ENTRYPOINT = _CURVE_INPUT / "ore_discountratio_eur.xml"
_SOURCE_ROOT = Path(__file__).resolve().parents[2] / "src"


def _stage_raw_case(tmp_path: Path, *, entrypoint_name: str = "ore.xml") -> tuple[Path, Path]:
    if not _ENTRYPOINT.is_file():
        pytest.skip("pinned raw DiscountRatio input is unavailable")
    case_root = tmp_path / "Examples/CurveBuilding"
    input_dir = case_root / "Input"
    input_dir.mkdir(parents=True)
    root = ET.parse(_ENTRYPOINT).getroot()
    setup = root.find("./Setup")
    assert setup is not None
    for parameter in setup.findall("./Parameter"):
        name = parameter.get("name")
        if name not in {
            "curveConfigFile", "marketConfigFile", "portfolioFile", "conventionsFile",
            "marketDataFile", "fixingDataFile", "pricingEnginesFile",
        }:
            continue
        reference = (parameter.text or "").strip()
        source = (_ENTRYPOINT.parent / reference).resolve()
        if not source.is_file():
            pytest.skip(f"raw DiscountRatio source is unavailable: {reference}")
        if source.is_relative_to(_CURVE_INPUT.resolve()):
            destination = input_dir / source.relative_to(_CURVE_INPUT.resolve())
        else:
            destination = tmp_path / "Examples/Input" / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    # The raw curve builder also consumes the shared general curve definitions.
    shared_curve = _SHARED_INPUT / "curveconfig.xml"
    if not shared_curve.is_file():
        pytest.skip("shared raw curve configuration is unavailable")
    (tmp_path / "Examples/Input").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(shared_curve, tmp_path / "Examples/Input/curveconfig.xml")
    entrypoint = input_dir / entrypoint_name
    ET.ElementTree(root).write(entrypoint, encoding="utf-8", xml_declaration=True)
    return case_root, entrypoint


def test_dispatches_raw_ratio_recipe_with_renamed_entrypoint_and_unrelated_cwd(
    tmp_path, monkeypatch,
):
    _, entrypoint = _stage_raw_case(tmp_path, entrypoint_name="renamed-request.xml")
    caller = tmp_path / "caller"
    caller.mkdir()
    monkeypatch.chdir(caller)
    monkeypatch.setenv("PYTHONPATH", str(_SOURCE_ROOT))

    decision = dispatch_ore_capability(entrypoint)

    assert decision.status is EngineCapabilityStatus.RESOLVED
    assert decision.capability == "curvebuilding_discount_ratio"
    example = decision.prepared_result
    assert example is not None
    assert len(example.coverage.columns) == 10
    assert len(example.pricing_result.trades) == 2
    assert {trade.trade_id for trade in example.pricing_result.trades} == {
        "FXFWD_1Y", "FXFWD_5Y",
    }
    assert len(example.yield_calibrations) == 10


def test_relative_case_root_invocation_resolves_renamed_discount_ratio_xml(
    tmp_path, monkeypatch,
):
    case_root, entrypoint = _stage_raw_case(tmp_path, entrypoint_name="renamed-ratio.xml")
    monkeypatch.chdir(case_root)
    monkeypatch.setenv("PYTHONPATH", str(_SOURCE_ROOT))

    relative = Path("Input/renamed-ratio.xml")
    decision = dispatch_ore_capability(relative)

    assert decision.status is EngineCapabilityStatus.RESOLVED
    assert decision.capability == "curvebuilding_discount_ratio"
    assert decision.prepared_result is not None
    assert decision.prepared_result.coverage.case_id == "renamed-ratio.xml"
    assert main([str(relative)]) == 0
    output = case_root / "Output/discountratio/eur_base"
    assert {path.name for path in output.iterdir()} == {
        "curves.csv", "flows.csv", "npv.csv", "todaysmarketcalibration.csv",
        "todaysmarketcalibration_cashflows.csv", "ingot_original_report_manifest.json", "log.txt",
    }


def test_ratio_dispatch_fails_closed_for_a_missing_configured_source(tmp_path, monkeypatch):
    _, entrypoint = _stage_raw_case(tmp_path)
    root = ET.parse(entrypoint).getroot()
    root.find("./Setup/Parameter[@name='portfolioFile']").text = "missing-portfolio.xml"
    ET.ElementTree(root).write(entrypoint, encoding="utf-8", xml_declaration=True)

    decision = dispatch_ore_capability(entrypoint)

    assert decision.status is EngineCapabilityStatus.INVALID_SUPPORTED
    assert decision.error and "portfolioFile" in decision.error

    def unexpected(*args, **kwargs):
        raise AssertionError("recognized invalid DiscountRatio input must not fall through")

    monkeypatch.setattr(engine, "resolve_pricing_request", unexpected)
    with pytest.raises(ValueError, match="portfolioFile"):
        engine.run(entrypoint)


def test_ratio_dispatch_fails_closed_for_unsupported_active_analytics(tmp_path):
    _, entrypoint = _stage_raw_case(tmp_path)
    root = ET.parse(entrypoint).getroot()
    analytic = ET.SubElement(root.find("./Analytics"), "Analytic", {"type": "unsupported"})
    ET.SubElement(analytic, "Parameter", {"name": "active"}).text = "Y"
    ET.ElementTree(root).write(entrypoint, encoding="utf-8", xml_declaration=True)

    decision = dispatch_ore_capability(entrypoint)

    assert decision.status is EngineCapabilityStatus.INVALID_SUPPORTED
    assert decision.error and "outside the DiscountRatio" in decision.error


def test_ratio_dispatch_rejects_unrendered_active_npv_parameters(tmp_path):
    _, entrypoint = _stage_raw_case(tmp_path)
    root = ET.parse(entrypoint).getroot()
    npv = root.find("./Analytics/Analytic[@type='npv']")
    ET.SubElement(npv, "Parameter", {"name": "additionalResults"}).text = "Y"
    ET.ElementTree(root).write(entrypoint, encoding="utf-8", xml_declaration=True)

    decision = dispatch_ore_capability(entrypoint)

    assert decision.status is EngineCapabilityStatus.INVALID_SUPPORTED
    assert decision.error and "additionalResults" in decision.error


def test_ordinary_cli_publishes_only_reports_produced_by_raw_ratio_builder(
    tmp_path, monkeypatch, capsys,
):
    case_root, entrypoint = _stage_raw_case(tmp_path)
    root = ET.parse(entrypoint).getroot()
    root.find("./Setup/Parameter[@name='outputPath']").text = "Output/ratio-run"
    ET.ElementTree(root).write(entrypoint, encoding="utf-8", xml_declaration=True)
    caller = tmp_path / "outside"
    caller.mkdir()
    monkeypatch.chdir(caller)
    monkeypatch.setenv("PYTHONPATH", str(_SOURCE_ROOT))

    decision = dispatch_ore_capability(entrypoint)
    assert decision.status is EngineCapabilityStatus.RESOLVED
    from ingot.adapters.curvebuilding_discountratio_cli import available_report_contents
    expected = available_report_contents(decision.prepared_result)

    status = main([str(entrypoint)])

    output = case_root / "Output/ratio-run"
    assert (status == 0) is decision.prepared_result.complete
    expected_names = tuple(name for name, _ in expected)
    receipt_name = "ingot_original_report_manifest.json"
    assert {path.name for path in output.iterdir()} == {*expected_names, receipt_name, "log.txt"}
    log = (output / "log.txt").read_text(encoding="utf-8")
    assert f"status: {'complete' if decision.prepared_result.complete else 'incomplete'}" in log
    assert f"planned reports: {', '.join((*expected_names, receipt_name))}" in log
    assert all((output / filename).read_text(encoding="utf-8") == content
               for filename, content in expected)
    unavailable = decision.prepared_result.unsupported_outputs
    if unavailable:
        assert status == 255
        assert "todaysmarketcalibration_cashflows.csv" in capsys.readouterr().out
        assert not (output / "todaysmarketcalibration_cashflows.csv").exists()
    import json
    manifest = json.loads((output / receipt_name).read_text())
    assert manifest["capability"] == "curvebuilding_discount_ratio"
    assert manifest["source_sha256"]


def test_engine_run_publishes_the_resolved_ratio_result(tmp_path, monkeypatch):
    case_root, entrypoint = _stage_raw_case(tmp_path)
    root = ET.parse(entrypoint).getroot()
    root.find("./Setup/Parameter[@name='outputPath']").text = "Output/engine-run"
    ET.ElementTree(root).write(entrypoint, encoding="utf-8", xml_declaration=True)
    caller = tmp_path / "engine-caller"
    caller.mkdir()
    monkeypatch.chdir(caller)
    monkeypatch.setenv("PYTHONPATH", str(_SOURCE_ROOT))

    manifest = engine.run(entrypoint)

    assert manifest["ordinary_request_complete"] == (
        "todaysmarketcalibration_cashflows.csv" in manifest["published_report_names"]
    )
    assert set(manifest["published_report_names"]) >= {
        "npv.csv", "flows.csv", "curves.csv", "todaysmarketcalibration.csv",
    }
    assert (case_root / "Output/engine-run/curves.csv").is_file()
    assert ((case_root / "Output/engine-run/todaysmarketcalibration_cashflows.csv").is_file()
            == manifest["ordinary_request_complete"])


def test_non_ratio_curves_entrypoint_does_not_enter_discount_ratio_dispatch(monkeypatch):
    other = _EXAMPLES / "CurveBuilding/Input/ore_consistency_ois.xml"
    if not other.is_file():
        pytest.skip("pinned consistency OIS input is unavailable")

    from ingot.adapters.discount_ratio_profile import discount_ratio_profile_matches
    from ingot.adapters.original_cli_reports import select_original_cli_capability

    # Ownership only: the non-ratio request has its own configured scope.
    # Actual 37-column publication and partial portfolio status are verified
    # separately by tests/integration/test_native_curvebuilding_curves.py;
    # this negative dispatch check need not repeat the whole portfolio build.
    assert not discount_ratio_profile_matches(other)
    assert select_original_cli_capability(other) == "curvebuilding_scoped_reports"

    calls = []
    prepared = object()

    def scoped_builder(path, capability, *, root, report_request):
        calls.append((path, capability))
        return prepared

    monkeypatch.setattr("ingot.adapters.original_cli_reports.build_original_cli_reports",
                        scoped_builder)
    decision = dispatch_ore_capability(other)
    assert decision.status is EngineCapabilityStatus.RESOLVED
    assert decision.capability == "original_cli_reports"
    assert decision.prepared_result is prepared
    assert calls == [(other, "curvebuilding_scoped_reports")]
