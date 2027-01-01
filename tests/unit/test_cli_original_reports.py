"""Fast raw-source CLI selector and report generation/ownership contracts."""
from __future__ import annotations

from tests.fixtures.test_source_roots import PYTHONORE_ROOT

import json
from hashlib import sha256
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

import pytest

from ingot import engine
from ingot.adapters.original_cli_reports import (
    OriginalCliReportBundle, select_original_cli_capability,
)
from ingot.cli import main
from ingot.engine import EngineCapabilityDispatch, EngineCapabilityStatus
from ingot.adapters.original_cli_completion import (
    core_analytics_complete, incomplete_artifact_diagnostic,
)


EXAMPLES = PYTHONORE_ROOT / 'Examples'


@pytest.mark.parametrize("missing", ("sensitivity", "xva"))
def test_core_completion_requires_every_requested_economic_analytic(missing):
    artifacts = ({"name": "npv", "analytic": "npv", "status": "COMPLETE"},
                 {"name": missing, "analytic": missing, "status": "UNSUPPORTED"})
    assert not core_analytics_complete(("npv", missing), artifacts)


def test_supplemental_only_missing_artifact_does_not_block_core_completion():
    artifacts = ({"name": "npv", "analytic": "npv", "status": "COMPLETE"},
                 {"name": "curves", "analytic": "curves", "status": "PARTIAL"},)
    assert core_analytics_complete(("npv", "curves"), artifacts)
    assert not core_analytics_complete(("curves",), artifacts)


def test_incomplete_artifact_diagnostic_uses_authoritative_produced_and_deferred_rows():
    diagnostic = incomplete_artifact_diagnostic((
        {"name": "baseline", "status": "COMPLETE"},
        {"name": "computed", "status": "COMPUTED"},
        {"name": "verified", "status": "VERIFIED"},
        {"name": "market_calibration", "analytic": "curves", "status": "PARTIAL",
         "output_files": ("coverage.json", "calibration.csv"),
         "unavailable_native_outputs": ("calibration.csv",), "blockers": ("missing source objects",)},
        {"name": "analytic_output:sensitivity/paths.csv", "status": "DEFERRED",
         "blockers": ("unsupported configuration",)},
        {"name": "unavailable_additional_results", "status": "UNSUPPORTED",
         "output_files": ("additional_results.csv",), "blockers": ("not implemented",)},
        {"name": "unused", "status": "UNSUPPORTED", "requested": False},
    ), published_report_names=("coverage.json",))
    assert "market_calibration (curves) (PARTIAL; published: coverage.json; " in diagnostic
    assert "not produced: calibration.csv; reason: missing source objects" in diagnostic
    assert "paths.csv (DEFERRED; deferred: paths.csv; reason: unsupported configuration)" in diagnostic
    assert "unavailable_additional_results (UNSUPPORTED; not produced: additional_results.csv" in diagnostic
    assert "published: calibration.csv" not in diagnostic
    assert "published: additional_results.csv" not in diagnostic
    assert all(name not in diagnostic for name in ("baseline", "computed", "verified", "unused"))
    published = incomplete_artifact_diagnostic((
        {"name": "analytic_output:sensitivity/parsensitivity.csv", "status": "PARTIAL"},
    ), published_report_names=("parsensitivity.csv",))
    assert "published: parsensitivity.csv" in published


def test_incomplete_diagnostic_does_not_use_stale_reports_or_hide_contradictory_computed_rows():
    diagnostic = incomplete_artifact_diagnostic((
        {"name": "expected_only", "status": "UNSUPPORTED", "output_files": "stale.csv"},
        {"name": "computed_without_file", "status": "COMPUTED", "output_files": "missing.csv"},
        {"name": "deferred_with_published_coverage", "status": "DEFERRED",
         "output_files": ("coverage.csv", "not_yet.csv"),
         "deferred_files": "not_yet.csv", "unavailable_native_outputs": "not_yet.csv"},
    ), published_report_names=("coverage.csv",))
    assert "expected_only (UNSUPPORTED; not produced: stale.csv)" in diagnostic
    assert "computed_without_file (COMPUTED; not produced: missing.csv)" in diagnostic
    assert "published: coverage.csv; deferred: not_yet.csv" in diagnostic
    assert "not produced: not_yet.csv" not in diagnostic


def test_missing_required_analytic_artifact_fails_closed():
    assert not core_analytics_complete(("npv", "xva"), (
        {"name": "npv", "analytic": "npv", "status": "COMPLETE"},))


def test_unknown_requested_analytic_remains_required():
    assert not core_analytics_complete(("npv", "futureAnalytic"), (
        {"name": "npv", "analytic": "npv", "status": "COMPLETE"},))


def test_incomplete_requested_cva_sensitivity_cannot_be_masked_by_complete_xva():
    artifacts = (
        {"name": "npv", "analytic": "npv", "status": "COMPLETE"},
        {"name": "raw_npv_cube", "analytic": "xva", "status": "COMPLETE"},
        {"name": "cva_sensitivity", "analytic": "xva", "status": "UNSUPPORTED"},
    )
    assert not core_analytics_complete(("npv", "xvaSensitivity"), artifacts)


def test_incomplete_nested_cva_sensitivity_fails_requested_xva():
    artifacts = (
        {"name": "raw_npv_cube", "analytic": "xva", "status": "COMPLETE"},
        {"name": "cva_sensitivity", "analytic": "xva", "status": "UNSUPPORTED"},
    )
    assert not core_analytics_complete(("xva",), artifacts)


def test_every_requested_xva_output_must_be_complete():
    artifacts = (
        {"name": "raw_npv_cube", "analytic": "xva", "status": "COMPLETE"},
        {"name": "cva_sensitivity", "analytic": "xva", "status": "COMPLETE"},
    )
    assert core_analytics_complete(("xva",), artifacts)


def test_standalone_xva_sensitivity_is_not_satisfied_by_completed_xva():
    artifacts = (
        {"name": "raw_npv_cube", "analytic": "xva", "status": "COMPLETE"},
        {"name": "xva_zero_sensitivity_cva", "analytic": "xvaSensitivity",
         "status": "UNSUPPORTED"},
    )
    assert not core_analytics_complete(("xva", "xvaSensitivity"), artifacts)


def test_classic_manifest_xva_and_standalone_sensitivity_outputs_complete():
    # Replays the prior classic manifest's economic artifact contract without
    # rerunning the native pricing CLI.
    artifacts = (
        {"name": "raw_npv_cube", "analytic": "xva", "status": "COMPLETE"},
        {"name": "cva_sensitivity", "analytic": "xva", "status": "COMPLETE"},
        {"name": "xva_zero_sensitivity_cva", "analytic": "xvaSensitivity",
         "status": "COMPLETE"},
        {"name": "xva_sensitivity_scenarios", "analytic": "xvaSensitivity",
         "status": "COMPLETE"},
        {"name": "xva_par_sensitivity", "analytic": "xvaSensitivity",
         "status": "COMPLETE"},
        {"name": "xva_sensitivity_jacobian", "analytic": "xvaSensitivity",
         "status": "COMPLETE"},
    )
    assert core_analytics_complete(("xva", "xvaSensitivity"), artifacts)


def _prepared_route_case(tmp_path: Path):
    source = tmp_path / "Input" / "request.xml"
    source.parent.mkdir()
    source.write_text("""<ORE><Setup>
      <Parameter name="outputPath">Output</Parameter>
    </Setup><Analytics><Analytic type="npv"><Parameter name="active">Y</Parameter>
    </Analytic></Analytics></ORE>""")
    bundle = OriginalCliReportBundle(
        "test-route", source.resolve(), sha256(source.read_bytes()).hexdigest(),
        ("npv", "sensitivity"), {"npv.csv": "npv\\n"}, False,
        "required sensitivity unsupported", (
            {"name": "npv", "analytic": "npv", "status": "COMPLETE"},
            {"name": "sensitivity", "analytic": "sensitivity", "status": "UNSUPPORTED"},
        ))
    return source, bundle


def test_cli_dispatches_and_publishes_prepared_report_generation_once(
    tmp_path, monkeypatch, capsys,
):
    source, bundle = _prepared_route_case(tmp_path)
    dispatch_calls = []
    publish_calls = []
    dispatch = EngineCapabilityDispatch(
        "original_cli_reports", EngineCapabilityStatus.RESOLVED, prepared_result=bundle)

    def resolve(*args, **kwargs):
        dispatch_calls.append(args)
        return dispatch

    from ingot.engine import publish_resolved_report_route

    def publish_once(*args, **kwargs):
        publish_calls.append(args)
        return publish_resolved_report_route(*args, **kwargs)

    monkeypatch.setattr(engine, "dispatch_ore_capability", resolve)
    monkeypatch.setattr(engine, "publish_resolved_report_route", publish_once)
    assert main([str(source)]) == 255
    assert len(dispatch_calls) == len(publish_calls) == 1
    manifest = json.loads((tmp_path / "Output/ingot_original_report_manifest.json").read_text())
    assert manifest["core_analytics_complete"] is False
    out = capsys.readouterr().out
    assert "Original request remains incomplete" in out
    assert "sensitivity (UNSUPPORTED)" in out


def test_cli_reports_incomplete_supplemental_request_without_failing_core(
    tmp_path, monkeypatch, capsys,
):
    source, _ = _prepared_route_case(tmp_path)
    bundle = OriginalCliReportBundle(
        "test-route", source.resolve(), sha256(source.read_bytes()).hexdigest(),
        ("npv", "curves"), {"npv.csv": "npv\n", "curves_coverage.csv": "partial\n"},
        False, "curve coverage gap", (
            {"name": "npv", "analytic": "npv", "status": "COMPLETE"},
            {"name": "curves", "analytic": "curves", "status": "PARTIAL",
             "blockers": ("curve coverage gap",)},
        ),
    )
    monkeypatch.setattr(engine, "dispatch_ore_capability", lambda *a, **k:
                        EngineCapabilityDispatch(
                            "original_cli_reports", EngineCapabilityStatus.RESOLVED,
                            prepared_result=bundle))

    assert main([str(source)]) == 0
    out = capsys.readouterr().out
    manifest = json.loads((tmp_path / "Output/ingot_original_report_manifest.json").read_text())
    assert manifest["complete"] is False
    assert manifest["core_analytics_complete"] is True
    assert "supplemental reports incomplete" in out
    assert "curves (PARTIAL; reason: curve coverage gap)" in out


def test_engine_publishes_prepared_route_once_without_redispatch(tmp_path, monkeypatch):
    from ingot import engine

    source, bundle = _prepared_route_case(tmp_path)
    dispatch = EngineCapabilityDispatch(
        "original_cli_reports", EngineCapabilityStatus.RESOLVED, prepared_result=bundle)
    dispatch_calls = []

    def resolve(*args, **kwargs):
        dispatch_calls.append(args)
        return dispatch

    monkeypatch.setattr(engine, "dispatch_ore_capability", resolve)
    manifest = engine.run(source)
    assert len(dispatch_calls) == 1
    assert manifest["core_analytics_complete"] is False
    assert manifest["published_report_names"] == ("npv.csv", "ingot_original_report_manifest.json")
    assert "sensitivity (UNSUPPORTED)" in manifest["diagnostic"]


def _stage(tmp_path: Path, relative: str) -> Path:
    if not EXAMPLES.joinpath(relative).is_file() or not (EXAMPLES / "Input").is_dir():
        pytest.skip("pinned raw PythonORE ORE examples are unavailable")
    examples = tmp_path / "Examples"
    shutil.copytree(EXAMPLES / "Input", examples / "Input")
    case_name, _input_name, xml_name = relative.split("/")
    input_target = examples / case_name / "Input"
    shutil.copytree(EXAMPLES / case_name / "Input", input_target)
    return input_target / xml_name


@pytest.mark.parametrize("relative,capability,files", (
    ("Exposure/Input/ore_fx.xml", "exposure_linear_lgm_original", ("npv.csv", "flows.csv")),
    ("Exposure/Input/ore_fra.xml", "exposure_linear_lgm_original", ("npv.csv", "flows.csv")),
    ("Exposure/Input/ore_capfloor.xml", "exposure_linear_lgm_original", ("npv.csv", "additional_results.csv")),
    ("MarketRisk/Input/ore_sensi.xml", "market_risk_sensitivity", ("sensitivity.csv", "parsensitivity.csv")),
))
def test_real_source_dispatch_publishes_only_prepared_partial_files(relative, capability, files,
                                                              tmp_path, monkeypatch, capsys):
    """No pricing or calibration here: real source selector and writer remain active."""
    source = _stage(tmp_path, relative)
    calls = []
    # This test replaces pricing in-process to exercise publication. The
    # isolated Exposure route has its own focused calendar tests.
    if ET.parse(source).getroot().findtext("./Setup/Parameter[@name='calendarAdjustment']"):
        def unexpected_calendar_worker(*_args, **_kwargs):
            pytest.fail("ineligible original report tried to start the EUR swap calendar worker")
        monkeypatch.setattr("ingot.adapters.ordinary_calendar_dispatch.subprocess.run", unexpected_calendar_worker)
        monkeypatch.setattr("ingot.adapters.exposure_calendar_guard.needs_exposure_calendar_worker", lambda *_, **__: False)
    report_content = {name: f"source,{name}\n" for name in files}

    def builder(path, selected, *, root, report_request, paths=None):
        calls.append((path.resolve(), selected))
        return OriginalCliReportBundle(selected, path.resolve(),
            sha256(path.read_bytes()).hexdigest(), ("npv",), report_content,
            False, "source route partial publication",
            ({"name": "unsupported_fixture", "status": "UNSUPPORTED", "blockers": ("unit stub",)},))

    monkeypatch.setattr("ingot.adapters.original_cli_reports.build_original_cli_reports", builder)
    assert main([str(source)]) == 255
    assert calls == [(source.resolve(), capability)]
    configured = ET.parse(source).getroot().findtext("./Setup/Parameter[@name='outputPath']", "Output")
    output = source.parent.parent / configured
    receipt = output / "ingot_original_report_manifest.json"
    manifest = json.loads(receipt.read_text())
    assert manifest["capability"] == capability and manifest["complete"] is False
    assert manifest["computed_report_files"] == list(files)
    assert {p.name for p in output.iterdir()} == {*files, receipt.name, "log.txt"}
    for name, text in report_content.items():
        assert (output / name).read_text() == text
    assert "status: incomplete" in (output / "log.txt").read_text()
    captured = capsys.readouterr()
    assert "Original request remains incomplete" in captured.out and not captured.err


def test_cli_succeeds_for_complete_core_with_truthful_supplemental_gap(tmp_path, monkeypatch, capsys):
    source = _stage(tmp_path, "Exposure/Input/ore_capfloor.xml")
    monkeypatch.setattr("ingot.adapters.exposure_calendar_guard.needs_exposure_calendar_worker", lambda *_, **__: False)

    def builder(path, selected, *, root, report_request, paths=None):
        reports = {"npv.csv": "npv\n", "flows.csv": "flows\n",
                   "additional_results.csv": "additional\n",
                   "curves_supported.csv": "curve\n", "curves_coverage.csv": "coverage\n"}
        artifacts = (
            {"name": "npv", "analytic": "npv", "status": "COMPLETE"},
            {"name": "cashflow", "analytic": "cashflow", "status": "COMPLETE"},
            {"name": "additional_results", "analytic": "additional_results", "status": "COMPLETE"},
            {"name": "curves", "analytic": "curves", "status": "PARTIAL", "blockers": ("coverage gap",)},
        )
        return OriginalCliReportBundle(selected, path.resolve(), sha256(path.read_bytes()).hexdigest(),
            ("npv", "cashflow", "additional_results", "curves"), reports, False,
            "supplemental coverage gap", artifacts)
    monkeypatch.setattr("ingot.adapters.original_cli_reports.build_original_cli_reports", builder)
    assert main([str(source)]) == 0
    out = capsys.readouterr().out
    assert "supplemental reports incomplete" in out
    configured = ET.parse(source).getroot().findtext("./Setup/Parameter[@name='outputPath']", "Output")
    output = source.parent.parent / configured
    manifest = json.loads((output / "ingot_original_report_manifest.json").read_text())
    assert manifest["complete"] is False and manifest["core_analytics_complete"] is True
    assert "status: partial" in (output / "log.txt").read_text()


def test_capability_selection_uses_active_analytics_and_product_types(tmp_path):
    ore_xml = _stage(tmp_path, "Exposure/Input/ore_fx.xml")
    assert select_original_cli_capability(ore_xml) == "exposure_linear_lgm_original"

    root = ET.parse(ore_xml).getroot()
    root.find("./Analytics/Analytic[@type='npv']/Parameter[@name='outputFileName']").text = "price-renamed.csv"
    root.find("./Setup/Parameter[@name='outputPath']").text = "PublishedElsewhere"
    ET.ElementTree(root).write(ore_xml, encoding="utf-8", xml_declaration=True)
    assert select_original_cli_capability(ore_xml) == "exposure_linear_lgm_original"


def test_generic_swap_request_does_not_select_original_product_route():
    ore_xml = Path(__file__).resolve().parents[1] / "fixtures/minimal_eur_swap/Input/ore.xml"
    assert select_original_cli_capability(ore_xml) is None


def test_fixed_float_curvebuilding_selects_narrow_source_route(tmp_path):
    case = tmp_path / "Examples" / "CurveBuilding" / "Input"
    case.mkdir(parents=True)
    (case / "portfolio.xml").write_text("""<Portfolio><Trade id="xccy">
      <TradeType>Swap</TradeType><SwapData><LegData><Currency>USD</Currency></LegData>
      <LegData><Currency>TRY</Currency></LegData></SwapData></Trade></Portfolio>""")
    (case / "market.xml").write_text("""<TodaysMarket>
      <DiscountingCurves id="default"><DiscountingCurve currency="TRY">
      Yield/TRY/TRY-IN-USD</DiscountingCurve></DiscountingCurves></TodaysMarket>""")
    (case / "curves.xml").write_text("""<CurveConfiguration><YieldCurves><YieldCurve>
      <CurveId>TRY-IN-USD</CurveId><Segments><CrossCurrency>
      <Type>Cross Currency Fix Float Swap</Type></CrossCurrency></Segments>
      </YieldCurve></YieldCurves></CurveConfiguration>""")
    source = case / "ore.xml"
    source.write_text("""<ORE><Setup><Parameter name="inputPath">Input</Parameter>
      <Parameter name="portfolioFile">portfolio.xml</Parameter>
      <Parameter name="marketConfigFile">market.xml</Parameter>
      <Parameter name="curveConfigFile">curves.xml</Parameter></Setup>
      <Markets><Parameter name="pricing">default</Parameter></Markets>
      <Analytics><Analytic type="npv"><Parameter name="active">Y</Parameter></Analytic>
      <Analytic type="cashflow"><Parameter name="active">Y</Parameter></Analytic>
      <Analytic type="curves"><Parameter name="active">Y</Parameter></Analytic>
      </Analytics></ORE>""")
    assert select_original_cli_capability(source) == "curvebuilding_fixed_float_ccs"


def test_single_term_swap_uses_typed_linear_dispatch_after_source_mutations(
    tmp_path, monkeypatch,
):
    """A supported term swap is selected from source contracts, not its example name."""
    from ingot.engine import dispatch_ore_capability, EngineCapabilityStatus

    source = _stage(tmp_path, "Exposure/Input/ore_swap.xml")
    case = source.parent.parent
    portfolio = source.parent / "portfolio_swap.xml"
    portfolio_root = ET.parse(portfolio).getroot()
    portfolio_root.find("./Trade").set("id", "RenamedTrade")
    ET.ElementTree(portfolio_root).write(portfolio, encoding="utf-8", xml_declaration=True)

    market = case.parent / "Input" / "todaysmarket.xml"
    market_root = ET.parse(market).getroot()
    forwarding = market_root.find("./IndexForwardingCurves[@id='default']/Index[@name='EUR-EURIBOR-6M']")
    assert forwarding is not None
    forwarding.text = "Yield/EUR/EUR3M"
    ET.ElementTree(market_root).write(market, encoding="utf-8", xml_declaration=True)

    renamed = source.with_name("renamed-source.xml")
    source.rename(renamed)
    assert select_original_cli_capability(renamed) == "exposure_linear_lgm_original"
    monkeypatch.setattr(
        "ingot.adapters.original_cli_reports.build_original_cli_reports",
        lambda path, capability, *, root, report_request: OriginalCliReportBundle(
            capability, path.resolve(), "0" * 64, ("npv",), {}, False,
            "dispatcher contract test"),
    )
    dispatch = dispatch_ore_capability(renamed)
    assert dispatch.status is EngineCapabilityStatus.RESOLVED
    assert dispatch.report_request is not None
    assert set(dispatch.report_request.active_by_name) == {
        "npv", "cashflow", "curves", "simulation", "xva",
    }
    assert dispatch.report_request.active_by_name["npv"].parameter("additionalResults") == "Y"
    assert dispatch.prepared_result.capability == "exposure_linear_lgm_original"


def test_active_xva_sensitivity_selects_generic_linear_route_when_standalone_xva_is_inactive(
    tmp_path,
):
    input_dir = tmp_path / "Input"
    input_dir.mkdir()
    source = input_dir / "ore.xml"
    source.write_text("""<ORE><Setup>
      <Parameter name="inputPath">Input</Parameter>
      <Parameter name="portfolioFile">portfolio.xml</Parameter>
    </Setup><Analytics>
      <Analytic type="npv"><Parameter name="active">Y</Parameter></Analytic>
      <Analytic type="simulation"><Parameter name="active">Y</Parameter></Analytic>
      <Analytic type="xva"><Parameter name="active">N</Parameter></Analytic>
      <Analytic type="xvaSensitivity"><Parameter name="active">Y</Parameter>
        <Parameter name="sensitivityConfigFile">sensitivity.xml</Parameter>
      </Analytic>
    </Analytics></ORE>""")
    (input_dir / "portfolio.xml").write_text("""<Portfolio><Trade id="SwapA">
      <TradeType>Swap</TradeType><SwapData><LegData><Currency>EUR</Currency>
      <LegType>Floating</LegType><FloatingLegData><Index>EUR-EURIBOR-6M</Index>
      </FloatingLegData></LegData></SwapData>
    </Trade></Portfolio>""")

    assert select_original_cli_capability(source) == "exposure_linear_lgm_original"

def test_cli_marks_a_complete_prepared_bundle_complete(tmp_path, monkeypatch, capsys):
    ore_xml = tmp_path / "ore.xml"
    ore_xml.write_text(
        "<ORE><Setup><Parameter name='outputPath'>Published</Parameter></Setup></ORE>",
        encoding="utf-8",
    )
    bundle = OriginalCliReportBundle(
        "test_capability", ore_xml.resolve(), "0" * 64, ("npv",),
        {"price.csv": "NPV\n1\n"}, True, "one prepared analytic",
    )
    monkeypatch.setattr(
        engine, "dispatch_ore_capability",
        lambda *_args, **_kwargs: EngineCapabilityDispatch(
            "original_cli_reports", EngineCapabilityStatus.RESOLVED,
            prepared_result=bundle),
    )

    assert main([str(ore_xml)]) == 0
    output_dir = tmp_path / "Published"
    assert {path.name for path in output_dir.iterdir()} == {
        "price.csv", "log.txt", "ingot_original_report_manifest.json"}
    receipt = json.loads((output_dir / "ingot_original_report_manifest.json").read_text())
    assert receipt["complete"] is True
    assert receipt["computed_report_files"] == ["price.csv"]
    log = (output_dir / "log.txt").read_text(encoding="utf-8")
    assert "status: complete" in log
    assert "planned reports: price.csv" in log
    assert capsys.readouterr().err == ""


def test_cli_same_output_path_complete_partial_complete(tmp_path, monkeypatch, capsys):
    source = tmp_path / "ore.xml"
    source.write_text(
        "<ORE><Setup><Parameter name='outputPath'>Published</Parameter></Setup></ORE>",
        encoding="utf-8",
    )
    output = tmp_path / "Published"
    output.mkdir()
    (output / "keep.txt").write_text("not owned by INGOT")
    receipt_name = "ingot_original_report_manifest.json"

    def dispatch(reports, complete, error=None):
        prepared = OriginalCliReportBundle(
            "test_capability", source.resolve(), "a" * 64, ("npv", "xva"),
            reports, complete, "test report generation", error=error)
        monkeypatch.setattr(
            engine, "dispatch_ore_capability",
            lambda *_args, **_kwargs: EngineCapabilityDispatch(
                "original_cli_reports", EngineCapabilityStatus.RESOLVED,
                prepared_result=prepared),
        )

    dispatch({"npv.csv": "NPV\n1\n", "xva.csv": "CVA\n1\n"}, True)
    assert main([str(source)]) == 0
    first = json.loads((output / receipt_name).read_text())
    assert first["complete"] is True
    assert (output / "xva.csv").exists()

    dispatch({"npv.csv": "NPV\n2\n"}, False, "XVA unsupported")
    assert main([str(source)]) == 255
    second = json.loads((output / receipt_name).read_text())
    assert second["complete"] is False
    assert second["generation_id"] != first["generation_id"]
    assert second["computed_report_files"] == ["npv.csv"]
    assert not (output / "xva.csv").exists()
    assert "status: incomplete" in (output / "log.txt").read_text()

    dispatch({"npv.csv": "NPV\n3\n", "xva.csv": "CVA\n3\n"}, True)
    assert main([str(source)]) == 0
    third = json.loads((output / receipt_name).read_text())
    assert third["complete"] is True
    assert third["generation_id"] != second["generation_id"]
    assert third["computed_report_files"] == ["npv.csv", "xva.csv"]
    assert third["error"] is None
    assert (output / "xva.csv").read_text() == "CVA\n3\n"
    assert (output / "keep.txt").read_text() == "not owned by INGOT"
    assert "status: complete" in (output / "log.txt").read_text()
    before_failed_rerun = {path.name: path.read_bytes() for path in output.iterdir()}
    monkeypatch.setattr(
        engine, "dispatch_ore_capability",
        lambda *_args, **_kwargs: EngineCapabilityDispatch(
            "test_capability", EngineCapabilityStatus.INVALID_SUPPORTED,
            error="rejected before publication"),
    )
    assert main([str(source)]) == 255
    assert {path.name: path.read_bytes() for path in output.iterdir()} == before_failed_rerun
    captured = capsys.readouterr()
    assert "rejected before publication" in captured.out
    assert captured.err == ""


@pytest.mark.parametrize(("index", "expected"), (
    ("GBP-SONIA", True), ("EUR-EONIA", True), ("USD-LIBOR-3M", False),
))
def test_generic_linear_route_selects_only_overnight_for_capfloor_only(tmp_path, index, expected):
    from ingot.adapters.original_cli_source import generic_linear_exposure_candidate

    source = tmp_path / "ore.xml"
    setup = ET.fromstring("""<ORE><Setup>
        <Parameter name="portfolioFile">portfolio.xml</Parameter>
        <Parameter name="inputPath">.</Parameter>
    </Setup></ORE>""")
    (tmp_path / "portfolio.xml").write_text(f"""<Portfolio><Trade id="One">
        <TradeType>CapFloor</TradeType><CapFloorData><LegData>
        <FloatingLegData><Index>{index}</Index></FloatingLegData>
        </LegData></CapFloorData>
    </Trade></Portfolio>""")
    assert generic_linear_exposure_candidate({"capfloor"}, source, setup) is expected


def test_ccs_bundle_loads_only_selected_report_builder(tmp_path, monkeypatch):
    import sys
    from contextlib import nullcontext
    from ingot.adapters import exposure_calendar_guard, original_cli_reports as reports
    from ingot.adapters.report_inputs import source_calibration_publication as calibration

    # Exercise the actual bundle selector while isolating the expensive valuation.
    source = tmp_path / "ore.xml"
    source.write_text("<ORE/>")
    calls = []
    def selected(path, *, paths):
        calls.append((path, paths))
        return "selected"

    monkeypatch.setattr(reports, "_build_ccs", selected)
    monkeypatch.setattr(exposure_calendar_guard, "exposure_calendar_preflight",
                        lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(calibration, "attach_source_calibration_reports",
                        lambda bundle, **kwargs: (bundle, "companions"))
    for name in ("market_risk_stress", "exposure_equity_xva_cli", "curvebuilding_cli"):
        monkeypatch.setitem(sys.modules, f"ingot.adapters.report_inputs.{name}", None)
    result = reports.build_original_cli_reports(source, "exposure_ccs_original")
    assert result == ("selected", "companions")
    assert calls == [(source.resolve(), None)]
