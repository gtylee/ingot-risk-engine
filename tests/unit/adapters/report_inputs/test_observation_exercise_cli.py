"""Original exercise CLI selects source capability and never overclaims partial reports."""
from __future__ import annotations

import csv
from hashlib import sha256
import json
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.original_cli_reports import (
    build_original_cli_reports, select_original_cli_capability,
)
from ingot.adapters.report_inputs import exposure_observation_exercise_cli as report_cli
from ingot.adapters.report_inputs import exposure_exercise_ordinary_publication as ordinary
from ingot.cli import main


def test_streamed_cube_filter_keeps_quoted_unicode_rows_across_chunk_boundaries():
    from ingot.adapters.report_inputs.exposure_observation_exercise_reports import (
        _filter_report_chunks, _filter_rows,
    )
    from ingot.reports.chunks import ReportChunks

    source = StringIO(newline="")
    writer = csv.writer(source, lineterminator="\n")
    writer.writerow(("#Id", "NettingSet", "DateIndex", "Date", "Sample", "Depth", "Value"))
    writer.writerow(('trade,"α"\r\nsecond', "complete,雪", 1, "2026-01-02", 2, 0, "1.25"))
    writer.writerow(("omitted β", "incomplete", 1, "2026-01-02", 2, 0, "2.50"))
    writer.writerow(("Ω\r", "complete,雪", 1, "2026-01-02", 3, 0, "3.75"))
    text = source.getvalue()
    payload = text.encode("utf-8")
    first_crlf = payload.index(b"\r\n")
    embedded_newline = payload.index(b"\nsecond") + 1
    quoted_row_end = payload.index(b"\"complete,\xe9\x9b\xaa\"") + len(b"\"complete,\xe9\x9b\xaa\"")
    cuts = sorted({first_crlf + 1, embedded_newline, quoted_row_end})
    blocks = tuple(payload[start:stop] for start, stop in zip((0, *cuts), (*cuts, len(payload))))
    streamed = ReportChunks(lambda: iter(blocks))
    keep = lambda row: row[1] == "complete,雪"

    expected = _filter_rows(text, keep).encode("utf-8")
    actual = b"".join(_filter_report_chunks(streamed, keep).iter_bytes())
    rows = list(csv.reader(StringIO(actual.decode("utf-8"))))

    assert actual == expected
    assert [row[0] for row in rows[1:]] == ['trade,"α"\r\nsecond', "Ω\r"]


@pytest.fixture
def source(tmp_path):
    folder = tmp_path / "Input"
    folder.mkdir()
    portfolio = folder / "positions.xml"
    portfolio.write_text('''<Portfolio>
      <Trade id="option"><Envelope><NettingSetId>complete</NettingSetId></Envelope><TradeType>Swaption</TradeType></Trade>
      <Trade id="callable"><Envelope><NettingSetId>complete</NettingSetId></Envelope><TradeType>CallableSwap</TradeType></Trade>
      <Trade id="unsupported"><Envelope><NettingSetId>incomplete</NettingSetId></Envelope><TradeType>Swaption</TradeType></Trade>
    </Portfolio>''')
    # Active XVA selects an explicit, regular CSA source under Setup inputPath.
    # Native ORE permits minimal inactive definitions without CSADetails.
    (folder / "netting.xml").write_text('''<NettingSetDefinitions>
      <NettingSet><NettingSetId>complete</NettingSetId><ActiveCSAFlag>false</ActiveCSAFlag></NettingSet>
      <NettingSet><NettingSetId>incomplete</NettingSetId><ActiveCSAFlag>false</ActiveCSAFlag></NettingSet>
    </NettingSetDefinitions>''')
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
        <Parameter name="csaFile">netting.xml</Parameter>
        <Parameter name="cubeFile">paths.csv.gz</Parameter>
        <Parameter name="scenarioFile">factors.csv.gz</Parameter>
        <Parameter name="rawCubeOutputFile">trade_marks.csv</Parameter>
        <Parameter name="netCubeOutputFile">net_marks.csv</Parameter>
        <Parameter name="exposureProfiles">Y</Parameter>
        <Parameter name="exposureProfilesByTrade">Y</Parameter>
      </Analytic></Analytics></ORE>''')
    return path


def _install_scope(monkeypatch):
    def unavailable(_):
        raise ValueError("ordinary pricing not represented in this test")
    monkeypatch.setattr(ordinary, "build_pricing_market_exercise_reports", unavailable)
    def compute(path):
        return SimpleNamespace(
            source_sha256={"oreXml": sha256(path.read_bytes()).hexdigest()},
            excluded={"unsupported": "unsupported source settlement"},
            complete_netting_sets=("complete",),
            source_netting_sets=("complete", "incomplete"),
            assignments=SimpleNamespace(trade_ids=("option", "callable")),
            numeraires=SimpleNamespace(path_ids=(0,1)), dates=(0,1,2),
            source=SimpleNamespace(assembly=SimpleNamespace(
                label="source assembly", assert_sources_unchanged=lambda: None)),
            csa_source=SimpleNamespace(assert_unchanged=lambda: None),
            active_csa=None,
        )

    monkeypatch.setattr(report_cli, "build_observation_exercise_exposure", compute)
    monkeypatch.setattr(report_cli, "render_observation_exercise_scoped_reports", lambda _, **__: {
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


@pytest.mark.parametrize("missing", ["selector", "selected_file"])
def test_cli_missing_selected_csa_preserves_previous_reports(source, monkeypatch, capsys, missing):
    if missing == "selector":
        tree = ET.parse(source)
        xva = tree.find("./Analytics/Analytic[@type='xva']")
        xva.remove(xva.find("Parameter[@name='csaFile']"))
        tree.write(source)
    else:
        # A valid decoy outside configured Input cannot stand in for the missing file.
        (source.parent / "netting.xml").rename(source.parent.parent / "netting.xml")

    output = source.parent.parent / "Published"
    output.mkdir()
    prior = output / "ingot_original_report_manifest.json"
    prior.write_bytes(b"previous generation")
    existing = output / "trade_marks.csv"
    existing.write_bytes(b"previous marks")

    def reject(_):
        pytest.fail("missing selected CSA must be rejected before valuation")

    monkeypatch.setattr(report_cli, "build_observation_exercise_exposure", reject)
    assert main([str(source)]) == 255
    assert "selected CSA source" in capsys.readouterr().out
    assert prior.read_bytes() == b"previous generation"
    assert existing.read_bytes() == b"previous marks"
    assert {p.name for p in output.iterdir()} == {prior.name, existing.name}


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


def _install_complete(monkeypatch):
    _install_scope(monkeypatch)
    old_compute = report_cli.build_observation_exercise_exposure
    old_renderer = report_cli.render_observation_exercise_scoped_reports

    def compute(path):
        run = old_compute(path)
        run.excluded = {}
        run.complete_netting_sets = run.source_netting_sets
        run.assignments.trade_ids = ("option", "callable", "unsupported")
        run.source_sha256["csaFile"] = "b" * 64
        run.stored_discounted_cube = "same complete cube"
        generated = SimpleNamespace(factor_order=("rates",), full_factor_order=("rates", "extra"))
        projection = SimpleNamespace(model=SimpleNamespace(process="source process"),
                                     omitted_factors=("extra",), ignored_inactive_correlations=())
        calibrated = SimpleNamespace(generated_paths=generated, pricing_market="source market")
        run.source = SimpleNamespace(calibrated_run=calibrated, projection=projection,
                                     assembly=run.source.assembly)
        return run

    def renderer(run, **options):
        return {**old_renderer(run, **options),
                "exposure_trade_unsupported_observation_scoped.csv": "computed exposure",
                "exposure_nettingset_incomplete_observation_scoped.csv": "now complete set"}

    def simulation(generated, market, cube, assembly, *, process, closeout_raw_cube=None):
        assert (market, cube, assembly.label, process) == (
            "source market", "same complete cube", "source assembly", "source process")
        assert closeout_raw_cube is None
        return b"computed native cube", b"computed native scenarios"

    def side(assembly, *, netting_sets, dates, expected_netting_sha256):
        assert assembly.label == "source assembly"
        assert expected_netting_sha256 == "b" * 64
        return {name: "verified inactive report" for net in netting_sets for name in (
            f"cva_sensitivity_nettingset_{net}.csv", f"colva_nettingset_{net}.csv")}

    monkeypatch.setattr(report_cli, "build_observation_exercise_exposure", compute)
    monkeypatch.setattr(report_cli, "render_observation_exercise_scoped_reports", renderer)
    monkeypatch.setattr(report_cli, "render_lgm_simulation_artifacts", simulation)
    monkeypatch.setattr(report_cli, "build_source_inactive_csa_side_reports", side)


def test_complete_observation_portfolio_uses_native_configured_names(source, monkeypatch):
    _install_complete(monkeypatch)
    bundle = build_original_cli_reports(source, select_original_cli_capability(source))
    assert not bundle.complete and bundle.error is None  # deterministic NPV/payment remain blocked
    assert "trade_marks.csv" in bundle.reports and "net_marks.csv" in bundle.reports
    assert "paths.csv.gz" in bundle.reports and "factors.csv.gz" in bundle.reports
    assert "xva.csv" in bundle.reports
    assert "exposure_trade_unsupported.csv" in bundle.reports
    assert "colva_nettingset_incomplete.csv" in bundle.reports
    assert not any("_scoped.csv" in name for name in bundle.reports)
    status = {row["name"]: row for row in bundle.artifacts}
    assert status["observation_exercise"]["status"] == "COMPLETE"
    assert status["simulation"]["status"] == "COMPLETE"
    assert not status["observation_exercise"]["unavailable_native_outputs"]
    assert not status["observation_exercise"]["strict_parity_claim"]
    assert status["npv"]["status"] == "UNSUPPORTED"


def test_active_side_analytics_never_fabricate_zero_reports(source, monkeypatch):
    _install_complete(monkeypatch)

    def active(*args, **kwargs):
        raise ValueError("active CVA sensitivity unsupported")

    monkeypatch.setattr(report_cli, "build_source_inactive_csa_side_reports", active)
    bundle = build_original_cli_reports(source, select_original_cli_capability(source))
    assert not bundle.error and not bundle.complete
    assert "xva.csv" in bundle.reports and "paths.csv.gz" in bundle.reports
    assert not any(name.startswith(("colva_", "cva_sensitivity_")) for name in bundle.reports)
    status = {row["name"]: row for row in bundle.artifacts}
    assert status["observation_exercise"]["status"] == "PARTIAL"
    assert "active CVA sensitivity" in str(status["observation_exercise"]["blockers"])
    assert status["simulation"]["status"] == "COMPLETE"


def test_failed_simulation_transport_keeps_computed_xva_outputs(source, monkeypatch):
    _install_complete(monkeypatch)

    def unsupported(*args, **kwargs):
        raise ValueError("unsupported source scenario currency")

    monkeypatch.setattr(report_cli, "render_lgm_simulation_artifacts", unsupported)
    bundle = build_original_cli_reports(source, select_original_cli_capability(source))
    assert not bundle.error and not bundle.complete
    assert "xva.csv" in bundle.reports
    assert "paths.csv.gz" not in bundle.reports and "factors.csv.gz" not in bundle.reports
    status = {row["name"]: row for row in bundle.artifacts}
    assert status["observation_exercise"]["status"] == "COMPLETE"
    assert status["simulation"]["status"] == "UNSUPPORTED"
    assert "unsupported source scenario currency" in str(status["simulation"]["blockers"])


def test_source_change_after_valuation_never_publishes_mixed_generation(source, monkeypatch):
    _install_complete(monkeypatch)
    old_compute = report_cli.build_observation_exercise_exposure

    def changed(path):
        run = old_compute(path)

        def assertion():
            raise ValueError("selected Exposure simulation source changed after resolution")

        run.source.assembly.assert_sources_unchanged = assertion
        return run

    monkeypatch.setattr(report_cli, "build_observation_exercise_exposure", changed)
    bundle = build_original_cli_reports(source, select_original_cli_capability(source))
    assert not bundle.complete and not bundle.reports
    assert "simulation source changed" in bundle.error


@pytest.mark.parametrize("colliding_name,calibration", [
    ("additional_results.csv", False),
    ("additional_results_pricing_scoped.csv", False),
    ("prices_pricing_scoped.csv", False),
    ("payments_pricing_scoped.csv", False),
    ("ADDITIONAL_RESULTS.CSV", False),
    ("exposure_trade_option.csv", False),
    ("cva_sensitivity_nettingset_complete.csv", False),
    ("fixings.csv", False),
    ("xva_observation_scoped.csv", False),
    ("todaysmarketcalibration.csv", True),
    ("todaysmarketcalibration_cashflows.csv", True),
    ("todaysmarketcalibration_rates_scoped.csv", True),
    ("todaysmarketcalibration_coverage.json", True),
])
def test_native_and_scoped_report_names_reserved_before_computation(
        source, monkeypatch, colliding_name, calibration):
    root = ET.parse(source)
    raw = root.find("./Analytics/Analytic[@type='xva']/Parameter[@name='rawCubeOutputFile']")
    raw.text = colliding_name
    if calibration:
        analytic = ET.SubElement(root.find("Analytics"), "Analytic", type="curves")
        ET.SubElement(analytic, "Parameter", name="active").text = "Y"
        ET.SubElement(analytic, "Parameter", name="outputTodaysMarketCalibration").text = "Y"
    root.write(source)

    def reject(_):
        pytest.fail("colliding source must be rejected before computing paths")

    monkeypatch.setattr(report_cli, "build_observation_exercise_exposure", reject)
    bundle = build_original_cli_reports(source, select_original_cli_capability(source))
    assert not bundle.complete and not bundle.reports
    assert "filenames collide" in bundle.error

def test_complete_and_partial_ordinary_reporting_independent_of_xva(source, monkeypatch):
    _install_scope(monkeypatch)
    # Use real native schema serializers for small typed ordinary reports.
    from datetime import date
    from ingot.reports.ore_npv import OreNpvReportRow
    from ingot.reports.additional_result_schema import NativeAdditionalResult, NativeAdditionalResultSet
    row = OreNpvReportRow("option", "Swaption", date(2030, 1, 2), 5., 7., "GBP",
        7., "GBP", 100., "GBP", 100., "complete", "cp")
    addendum = NativeAdditionalResultSet("option", {}, {"delta":NativeAdditionalResult("double", 3.)})
    result = SimpleNamespace(npv=(row,), cashflows=(), additional_results=(addendum,),
                             excluded={"unsupported":"term unavailable"})
    monkeypatch.setattr(ordinary, "build_pricing_market_exercise_reports", lambda _: result)
    bundle = build_original_cli_reports(source, select_original_cli_capability(source))
    assert bundle.error is None
    assert "prices_pricing_scoped.csv" in bundle.reports
    assert "prices.csv" not in bundle.reports
    assert "additional_results_pricing_scoped.csv" in bundle.reports
    assert "additional_results.csv" not in bundle.reports
    # Full coverage, independent of the existing partial simulation.
    from dataclasses import replace
    result.npv = tuple(replace(row, trade_id=tid)
                       for tid in ("option", "callable", "unsupported"))
    result.excluded = {}
    bundle = build_original_cli_reports(source, select_original_cli_capability(source))
    assert bundle.error is None
    assert "prices.csv" in bundle.reports and "payments.csv" in bundle.reports
    assert "prices_pricing_scoped.csv" not in bundle.reports
    statuses = {a["name"]:a["status"] for a in bundle.artifacts}
    assert statuses["observation_exercise"] == "PARTIAL"
    assert statuses["npv"] == statuses["cashflow"] == "COMPLETE"
    assert statuses["additional_results"] == "PARTIAL"


def test_callable_only_book_uses_exercise_route(source):
    portfolio = source.parent / "positions.xml"
    tree = ET.parse(portfolio)
    for trade_type in tree.findall("./Trade/TradeType"):
        trade_type.text = "CallableSwap"
    tree.write(portfolio)
    assert select_original_cli_capability(source) == "exposure_observation_exercise"
    root = ET.parse(source)
    root.find("./Analytics/Analytic[@type='xva']/Parameter[@name='active']").text = "N"
    root.write(source)
    assert select_original_cli_capability(source) is None
