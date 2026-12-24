import shutil
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from ingot import engine
from ingot.engine import EngineCapabilityStatus, dispatch_ore_capability


from tests.fixtures.original_dispatch_inventory import (ORE_ROOT, ORIGINAL_ENTRYPOINTS, ORIGINAL_REPORT_CAPABILITIES)


def test_original_eleven_entrypoints_dispatch_source_bounded_capabilities(monkeypatch):
    """Use every real source XML and selector; isolate expensive valuation/report builders."""
    from ingot.adapters.original_cli_reports import OriginalCliReportBundle

    called = []
    ratio_result = object()

    def ratio_builder(source):
        called.append(("curvebuilding_discount_ratio", source.resolve()))
        return ratio_result

    def original_builder(source, capability, *, root, report_request):
        called.append((capability, source.resolve()))
        return OriginalCliReportBundle(capability, source.resolve(),
            sha256(source.read_bytes()).hexdigest(), ("npv",), {}, False, "route test")

    monkeypatch.setattr(
        "ingot.adapters.report_inputs.curvebuilding_discountratio.build_curvebuilding_discountratio_example",
        ratio_builder)
    monkeypatch.setattr("ingot.adapters.original_cli_reports.build_original_cli_reports", original_builder)
    for relative in ORIGINAL_ENTRYPOINTS:
        entrypoint = ORE_ROOT / relative
        assert entrypoint.is_file(), f"missing original ORE entrypoint {relative}"
        before = len(called)
        decision = dispatch_ore_capability(entrypoint, working_directory=entrypoint.parent.parent)
        if relative == "Examples/MinimalSetup/Input/ore.xml":
            assert decision.status is EngineCapabilityStatus.RESOLVED
            assert decision.request is not None
            assert len(called) == before
        elif relative == "Examples/CurveBuilding/Input/ore_discountratio_eur.xml":
            assert decision.status is EngineCapabilityStatus.RESOLVED
            assert decision.capability == "curvebuilding_discount_ratio"
            assert decision.prepared_result is ratio_result
            assert called[before:] == [("curvebuilding_discount_ratio", entrypoint.resolve())]
        elif relative in ORIGINAL_REPORT_CAPABILITIES:
            expected = ORIGINAL_REPORT_CAPABILITIES[relative]
            assert decision.status is EngineCapabilityStatus.RESOLVED, relative
            assert decision.capability == "original_cli_reports"
            assert decision.prepared_result.capability == expected
            assert decision.prepared_result.source_sha256 == sha256(entrypoint.read_bytes()).hexdigest()
            assert called[before:] == [(expected, entrypoint.resolve())]
        else:
            assert decision.status is EngineCapabilityStatus.NOT_APPLICABLE, relative
            assert decision.request is None
            assert len(called) == before


def _stage_minimal_setup(tmp_path: Path, entrypoint_name: str = "ore.xml") -> tuple[Path, Path]:
    native_input = ORE_ROOT / "Examples/MinimalSetup/Input"
    native_shared = ORE_ROOT / "Examples/Input"
    if not native_input.is_dir() or not native_shared.is_dir():
        pytest.skip("pinned raw MinimalSetup inputs are unavailable")
    case = tmp_path / "Examples/MinimalSetup"
    input_dir = case / "Input"
    input_dir.mkdir(parents=True)
    for source in native_input.iterdir():
        if source.is_file():
            shutil.copyfile(source, input_dir / source.name)
    if entrypoint_name != "ore.xml":
        (input_dir / entrypoint_name).write_bytes((input_dir / "ore.xml").read_bytes())
    shared = tmp_path / "Examples/Input"
    shared.mkdir(parents=True)
    shutil.copyfile(native_shared / "pricingengine.xml", shared / "pricingengine.xml")
    return case, input_dir / entrypoint_name


@pytest.mark.parametrize("entrypoint_name", ("ore.xml", "renamed-request.xml"))
def test_engine_runner_dispatches_source_request_from_an_unrelated_cwd(
    tmp_path, monkeypatch, entrypoint_name,
):
    case, entrypoint = _stage_minimal_setup(tmp_path, entrypoint_name)
    outside = tmp_path / "caller"
    outside.mkdir()
    monkeypatch.chdir(outside)
    calls = []

    def source_runner(path, *, request=None):
        calls.append((path, request))
        return {"ordinary_request_complete": False, "blocked_analytics": (("simulation", "diagnostic"),)}

    monkeypatch.setattr(
        "ingot.adapters.minimal_setup_original_cli.run_original_minimal_setup_cli",
        source_runner,
    )
    decision = dispatch_ore_capability(entrypoint)
    assert decision.status is EngineCapabilityStatus.RESOLVED
    assert decision.request is not None
    assert decision.request.input_root == (case / "Input").resolve()
    assert decision.request.source_sha256["ore.xml"] == sha256(entrypoint.read_bytes()).hexdigest()

    result = engine.run(entrypoint)
    assert result["ordinary_request_complete"] is False
    assert len(calls) == 1
    assert calls[0][0] == entrypoint
    assert calls[0][1].ore_file == entrypoint.resolve()


def test_engine_runner_fails_closed_for_unsupported_analytics_before_generic_parser(
    tmp_path, monkeypatch,
):
    _, entrypoint = _stage_minimal_setup(tmp_path)
    root = ET.parse(entrypoint).getroot()
    analytic = ET.SubElement(root.find("./Analytics"), "Analytic", {"type": "unsupported"})
    ET.SubElement(analytic, "Parameter", {"name": "active"}).text = "Y"
    ET.ElementTree(root).write(entrypoint, encoding="utf-8", xml_declaration=True)

    def unexpected(*args, **kwargs):
        raise AssertionError("unsupported source request must not reach generic parsing or valuation")

    monkeypatch.setattr(engine, "resolve_pricing_request", unexpected)
    monkeypatch.setattr(
        "ingot.adapters.minimal_setup_original_cli.run_original_minimal_setup_cli",
        unexpected,
    )
    decision = dispatch_ore_capability(entrypoint)
    assert decision.status is EngineCapabilityStatus.INVALID_SUPPORTED
    assert "unsupported active analytics" in decision.error
    with pytest.raises(ValueError, match="unsupported active analytics"):
        engine.run(entrypoint)


def test_ordinary_pricing_passes_staged_publication_mode_to_generic_route(tmp_path, monkeypatch):
    entrypoint = tmp_path / "ore.xml"
    entrypoint.write_text("<ORE/>", encoding="utf-8")
    root = ET.parse(entrypoint).getroot()
    observed = []
    monkeypatch.setattr(engine, "requires_fixing_aware_swap_contract", lambda *a, **k: False,
                        raising=False)
    monkeypatch.setattr("ingot.adapters.ore_swap_request.requires_fixing_aware_swap_contract",
                        lambda *a, **k: False)
    monkeypatch.setattr("ingot.adapters.ordinary_calendar_dispatch.bind_ordinary_calendar",
                        lambda *a, **k: None)

    def generic(path, parsed, calendar, *, publish_reports=True):
        observed.append((path, parsed, calendar, publish_reports))
        return "priced"

    monkeypatch.setattr(engine, "_run_generic_resolved_calendar", generic)
    assert engine.run_ordinary_pricing(entrypoint, root=root, publish_reports=False) == "priced"
    assert observed == [(entrypoint, root, None, False)]


def test_generic_pricing_can_defer_report_files_until_bundle_publication(tmp_path, monkeypatch):
    from types import SimpleNamespace

    entrypoint = tmp_path / "ore.xml"
    entrypoint.write_text("<ORE/>", encoding="utf-8")
    root = ET.parse(entrypoint).getroot()
    request = SimpleNamespace(
        portfolio=(), context=object(), output_dir=tmp_path, reports={},
        use_at_par_coupons_trades=False, source_files={},
        include_past_cashflows=False,
        validate_sources_current=lambda: None,
    )
    priced = SimpleNamespace(npvs={}, valuations=(), cashflows=(),
                             fx_swap_legs=(), fx_swap_cashflows=())
    monkeypatch.setattr(engine, "resolve_pricing_request", lambda *a, **k: (request, {}))
    market = SimpleNamespace(index_overrides={})
    monkeypatch.setattr("ingot.adapters.market_inputs.ore_physical_fx_market.build_eur_usd_physical_market",
                        lambda _: market)
    monkeypatch.setattr(engine, "compile_cashflow_specs", lambda *a, **k: ())
    monkeypatch.setattr(engine, "evaluate_cashflows", lambda *a, **k: ())
    monkeypatch.setattr(engine, "price", lambda *a, **k: priced)
    monkeypatch.setattr(engine, "PricingResult", lambda *args: "staged")
    monkeypatch.setattr(engine, "write_setup_formatted_reports",
                        lambda *a, **k: pytest.fail("staged route must not publish early"))

    result = engine._run_generic_resolved_calendar(
        entrypoint, root, None, publish_reports=False)
    assert result == "staged"



def test_mpor_original_pair_dispatch_resolves_and_requires_owned_predecessor(tmp_path, monkeypatch):
    """A known MPOR consumer must never fall back to generic pricing."""
    fixture = Path(__file__).resolve().parents[1] / "fixtures/ore_mpor_predecessor/Examples"
    examples = tmp_path / "Examples"
    shutil.copytree(fixture, examples)
    folder = examples / "ExposureWithCollateral/Input"
    producer, consumer = folder / "ore.xml", folder / "ore_mpor.xml"
    # Keep all original raw files byte-identical. The source parser recognizes
    # this pinned producer's 1,000-path contract; restrict only the diagnostic
    # numerical workload in this dispatcher unit test, not its source routing.
    from ingot.adapters.scenario_inputs import ore_mpor_cli_artifacts
    build = ore_mpor_cli_artifacts.build_ore_mpor_predecessor_run

    def four_path_run(*args, **kwargs):
        return build(*args, **kwargs, path_count=4)

    monkeypatch.setattr(ore_mpor_cli_artifacts, "build_ore_mpor_predecessor_run", four_path_run)
    output = folder.parent / "Output"
    assert not output.exists()

    missing = dispatch_ore_capability(consumer)
    assert missing.status is EngineCapabilityStatus.RESOLVED
    assert missing.capability == "original_cli_reports"
    bundle = missing.prepared_result
    assert bundle.capability == "exposure_mpor_consumer"
    assert bundle.complete is False and dict(bundle.reports) == {}
    assert "committed INGOT producer receipt" in bundle.error
    assert not output.exists()

    resolved = dispatch_ore_capability(producer)
    assert resolved.status is EngineCapabilityStatus.RESOLVED
    assert resolved.capability == "original_cli_reports"
    bundle = resolved.prepared_result
    assert bundle.capability == "exposure_mpor_producer"
    assert bundle.error is None and bundle.complete is False
    assert {"cube.csv.gz", "scenariodata.csv.gz", "xva.csv"} <= set(bundle.reports)
    provenance = next(a for a in bundle.artifacts if a["name"] == "predecessor_source_identity")
    assert provenance["status"] == "COMPLETE" and provenance["samples"] == 4
    assert not output.exists()
