import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path

import pytest

from ingot.adapters.report_inputs.exposure_fra_manifest import (
    COMPLETE,
    INACTIVE,
    UNSUPPORTED,
    ExposureFraArtifactStatus,
    build_original_exposure_fra_deterministic_manifest,
)
from ingot.adapters.report_inputs.exposure_fra_reports import render_original_exposure_fra_reports
from ingot.adapters.report_inputs.exposure_fra_types import ExposureFraReportError
from ingot.reports.ore_csv_schema import FLOW_COLUMNS, NPV_COLUMNS


ORE = Path(
    "/private/tmp/pythonore-native-coverage-20261204-final/"
    "exposure_capfloor_xva/native/Examples/Exposure/Input/ore_fra.xml"
)


@pytest.fixture(scope="module")
def report_bundle():
    if not ORE.exists():
        pytest.skip("pinned original Exposure source unavailable")
    return render_original_exposure_fra_reports(ORE)


@pytest.fixture(scope="module")
def manifest(report_bundle):
    return build_original_exposure_fra_deterministic_manifest(
        ORE, report_bundle=report_bundle,
    )


def test_original_fra_manifest_closes_rows_and_lists_unavailable_requests(manifest):
    assert set(manifest.reports) == {"npv.csv", "flows.csv", "curves_supported.csv", "curves_coverage.csv"}
    assert manifest.source_entrypoint_sha256 == sha256(ORE.read_bytes()).hexdigest()
    assert len(manifest.valuation_digest) == 64
    assert len(manifest.market_source_sha256) >= 8
    assert manifest.requested_analytics == ("npv", "cashflow", "curves", "simulation", "xva")
    assert not manifest.requested_artifacts_complete

    status = {item.name: item for item in manifest.artifacts}
    assert status["npv"].status == COMPLETE
    assert status["npv"].output_files == ("npv.csv",)
    assert status["npv"].row_count == 4
    assert status["cashflow"].status == COMPLETE
    assert status["cashflow"].output_files == ("flows.csv",)
    assert status["cashflow"].row_count == 61

    assert status["curves"].status == UNSUPPORTED
    assert status["curves"].output_files == ("curves.csv",)
    assert len(status["curves"].blockers) == 6
    assert status["market_calibration"].status == UNSUPPORTED
    assert status["simulation"].status == UNSUPPORTED
    assert status["simulation"].output_files == ("cube.csv.gz", "scenariodata.csv.gz")
    assert status["xva"].status == UNSUPPORTED
    assert status["xva"].output_files == ("rawcube.csv", "netcube.csv")
    assert status["xva_exposure_profiles"].status == UNSUPPORTED
    assert status["xva_exposure_profiles_by_trade"].status == UNSUPPORTED
    assert status["xva_cva"].status == UNSUPPORTED
    assert status["additional_results"].status == INACTIVE
    assert status["initialMargin"].status == INACTIVE

    npv_reader = csv.DictReader(StringIO(manifest.reports["npv.csv"]))
    assert tuple(npv_reader.fieldnames or ()) == NPV_COLUMNS
    assert [row["#TradeId"] for row in npv_reader] == [
        "averageOIS", "averageOIS1", "averageOIS2", "fra1",
    ]
    flow_reader = csv.DictReader(StringIO(manifest.reports["flows.csv"]))
    assert tuple(flow_reader.fieldnames or ()) == FLOW_COLUMNS
    assert len(list(flow_reader)) == 61


def test_manifest_can_wrap_an_existing_bundle_without_repricing(report_bundle, monkeypatch):
    from ingot.adapters.report_inputs import exposure_fra_manifest as module

    def unexpected_revaluation(_):
        raise AssertionError("existing source-bound report bundle should be reused")

    monkeypatch.setattr(module, "render_original_exposure_fra_reports", unexpected_revaluation)
    result = build_original_exposure_fra_deterministic_manifest(
        ORE, report_bundle=report_bundle,
    )
    assert {key: result.reports[key] for key in report_bundle.reports} == report_bundle.reports
    assert {"curves_supported.csv", "curves_coverage.csv"} <= set(result.reports)
    assert result.valuation_digest == report_bundle.valuation_digest


def test_manifest_default_calls_the_existing_report_builder_once(monkeypatch):
    from ingot.adapters.report_inputs import exposure_fra_manifest as module

    original = module.render_original_exposure_fra_reports
    calls = []

    def counted(source):
        calls.append(source)
        return original(source)

    monkeypatch.setattr(module, "render_original_exposure_fra_reports", counted)
    result = build_original_exposure_fra_deterministic_manifest(ORE)
    assert calls == [ORE.resolve()]
    assert set(result.reports) == {"npv.csv", "flows.csv", "curves_supported.csv", "curves_coverage.csv"}


def test_manifest_rejects_bundle_from_different_xml_bytes(report_bundle, tmp_path):
    changed = tmp_path / "ore_fra.xml"
    changed.write_bytes(ORE.read_bytes() + b"\n")
    with pytest.raises(ExposureFraReportError, match="different source entrypoint"):
        build_original_exposure_fra_deterministic_manifest(
            changed, report_bundle=report_bundle,
        )


def test_artifact_status_requires_a_blocker_for_unsupported_output():
    with pytest.raises(ValueError, match="blocker"):
        ExposureFraArtifactStatus("simulation", "simulation", True, UNSUPPORTED,
                                  ("cube.csv.gz",))
