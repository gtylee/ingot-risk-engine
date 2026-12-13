"""Manifest the deterministic report files available for raw Exposure FX."""

from tests.fixtures.test_source_roots import PYTHONORE_ROOT
from csv import DictReader
from dataclasses import replace
from datetime import date
from hashlib import sha256
from io import StringIO
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.report_inputs.exposure_fx_forward import (
    populate_exposure_fx_forward_additional_results,
)
from ingot.adapters.report_inputs.exposure_fx_manifest import (
    COMPLETE, INACTIVE, UNSUPPORTED,
    ExposureFxArtifactStatus, ExposureFxManifestError,
    build_original_exposure_fx_deterministic_manifest,
)
from ingot.adapters.report_inputs.exposure_fx_option import (
    populate_exposure_fx_option_additional_results,
)
from ingot.adapters.report_inputs.exposure_fx_source import _validate_source_portfolio
from ingot.domain import RunRequest, ValuationContext
from ingot.ore_definitions.npv import parse_npv_report_config
from ingot.reports.additional_result_serialization import ADDITIONAL_RESULTS_FILENAME
from ingot.reports.ore_csv_schema import NPV_COLUMNS


ORE = PYTHONORE_ROOT / 'Examples/Exposure/Input/ore_fx.xml'


@pytest.fixture(scope="module")
def built():
    if not ORE.exists():
        pytest.skip("pinned original Exposure FX source unavailable")
    source = ORE.resolve()
    assembly = assemble_exposure_market(source)
    root = ET.parse(source).getroot()
    config = parse_npv_report_config(root)
    files = assembly.source_files
    request = RunRequest(
        ValuationContext(assembly.asof, config.base_currency), (), source.parent,
        source.parent / "__reports_not_written__", files["marketDataFile"],
        files["fixingDataFile"], files["curveConfigFile"], files["conventionsFile"],
        files["marketConfigFile"],
        assembly.roles["pricing"].selector.requested_configuration,
        {"npv": config.resolved_output_file_name},
        imply_todays_fixings=(root.findtext(
            "./Setup/Parameter[@name='implyTodaysFixings']", "N",
        ) == "Y"),
    )
    forward_trades, _ = _validate_source_portfolio(request)
    forwards = populate_exposure_fx_forward_additional_results(
        replace(request, portfolio=tuple(forward_trades.values())), assembly=assembly,
    )
    options = populate_exposure_fx_option_additional_results(request, assembly=assembly)
    manifest = build_original_exposure_fx_deterministic_manifest(
        source, assembly=assembly, forward_population=forwards,
        option_population=options,
    )
    return assembly, forwards, options, manifest


def test_original_fx_manifest_emits_only_complete_deterministic_reports(built):
    assembly, _, _, manifest = built
    assert set(manifest.reports) == {"npv.csv", ADDITIONAL_RESULTS_FILENAME, "curves.csv"}
    assert manifest.source_entrypoint_sha256 == sha256(ORE.read_bytes()).hexdigest()
    assert manifest.market_source_sha256 == assembly.source_sha256
    assert len(manifest.valuation_digest) == 64
    assert manifest.requested_analytics == ("npv", "cashflow", "curves", "simulation", "xva")
    assert not manifest.requested_artifacts_complete
    assert manifest.source_trade_ids == (
        "FXFWD_EURUSD_10Y", "FX_CALL_OPTION_EURUSD_10Y",
        "FX_PUT_OPTION_EURUSD_10Y", "FXFWD_MATURING", "FX_CALL_MATURING",
    )
    assert len(manifest.npv_rows) == 5

    statuses = {item.name: item for item in manifest.artifacts}
    assert statuses["npv"].status == COMPLETE
    assert statuses["npv"].row_count == 5
    assert statuses["additional_results"].status == COMPLETE
    assert statuses["additional_results"].row_count == 98
    assert statuses["cashflow"].status == UNSUPPORTED
    assert statuses["cashflow"].output_files == ("flows.csv",)
    assert "cashFlowResults" in statuses["cashflow"].blockers[0]
    assert statuses["curves"].status == COMPLETE
    assert statuses["curves"].output_files == ("curves.csv",)
    assert not statuses["curves"].blockers
    assert statuses["curves"].row_count == 240
    assert manifest.curve_coverage is not None
    assert len(manifest.curve_coverage.supported_column_names) == 37
    assert statuses["market_calibration"].status == UNSUPPORTED
    assert statuses["market_calibration"].output_files == (
        "todaysmarketcalibration.csv", "todaysmarketcalibration_cashflows.csv",
    )
    assert statuses["simulation"].status == UNSUPPORTED
    assert statuses["simulation"].output_files == ("cube.csv.gz", "scenariodata.csv.gz")
    assert statuses["xva"].status == UNSUPPORTED
    assert statuses["xva"].output_files == ("rawcube.csv", "netcube.csv")
    assert statuses["xva_exposure_profiles"].status == UNSUPPORTED
    assert statuses["xva_exposure_profiles_by_trade"].status == UNSUPPORTED
    assert statuses["xva_cva"].status == UNSUPPORTED
    assert "flows.csv" not in manifest.reports
    assert "curves.csv" in manifest.reports
    assert "cube.csv.gz" not in manifest.reports


def test_fx_npv_and_additional_rows_keep_event_date_trades(built):
    _, _, _, manifest = built
    npv = DictReader(StringIO(manifest.reports["npv.csv"]))
    assert tuple(npv.fieldnames or ()) == NPV_COLUMNS
    rows = list(npv)
    assert [row["#TradeId"] for row in rows] == list(manifest.source_trade_ids)
    values = {row["#TradeId"]: row for row in rows}
    assert float(values["FXFWD_EURUSD_10Y"]["NPV(Base)"]) == pytest.approx(179397.791901)
    assert float(values["FX_CALL_OPTION_EURUSD_10Y"]["NPV(Base)"]) == pytest.approx(255094.068908)
    assert float(values["FX_PUT_OPTION_EURUSD_10Y"]["NPV(Base)"]) == pytest.approx(75717.508181)
    assert values["FXFWD_MATURING"]["NPV"] == "0.000000"
    assert values["FX_CALL_MATURING"]["NPV"] == "0.000000"
    assert values["FXFWD_MATURING"]["Maturity"] == "2016-02-05"
    assert values["FX_CALL_MATURING"]["Maturity"] == "2016-02-05"

    assert {trade_id: len(flows) for trade_id, flows in manifest.cashflow_results.items()} == {
        "FXFWD_EURUSD_10Y": 2,
        "FX_CALL_OPTION_EURUSD_10Y": 1,
        "FX_PUT_OPTION_EURUSD_10Y": 1,
        "FXFWD_MATURING": 0,
        "FX_CALL_MATURING": 0,
    }
    forward_flows = manifest.cashflow_results["FXFWD_EURUSD_10Y"]
    assert [(flow.amount, flow.currency, flow.pay_date) for flow in forward_flows] == [
        (1_000_000.0, "EUR", date(2026, 3, 2)),
        (-1_100_000.0, "USD", date(2026, 3, 2)),
    ]
    call_flow = manifest.cashflow_results["FX_CALL_OPTION_EURUSD_10Y"][0]
    put_flow = manifest.cashflow_results["FX_PUT_OPTION_EURUSD_10Y"][0]
    assert call_flow.amount == pytest.approx(0.3594669847157024, abs=1e-14)
    assert (call_flow.currency, call_flow.pay_date) == ("", date(2026, 3, 1))
    assert put_flow.amount == pytest.approx(0.10669767616533798, abs=1e-14)
    assert (put_flow.currency, put_flow.pay_date) == ("", date(2026, 3, 1))
    assert len(manifest.additional_result_rows) == 5
    expired = next(row for row in manifest.additional_result_rows
                   if row.trade_id == "FX_CALL_MATURING")
    assert expired.event_context is not None
    assert expired.event_context.event_status == "expired"
    settled = next(row for row in manifest.additional_result_rows
                   if row.trade_id == "FXFWD_MATURING")
    assert settled.event_context is not None
    assert settled.event_context.event_status == "settled"

    extra = DictReader(StringIO(manifest.reports[ADDITIONAL_RESULTS_FILENAME]))
    extra_rows = list(extra)
    assert len(extra_rows) == 98
    assert all(row["#TradeId"] in manifest.source_trade_ids for row in extra_rows)
    assert any(row["#TradeId"] == "FXFWD_MATURING" and row["ResultId"] == "valueDate"
               for row in extra_rows)
    assert any(row["#TradeId"] == "FX_CALL_MATURING" and row["ResultId"] == "boughtAmount"
               for row in extra_rows)
    result_values = {
        (row["#TradeId"], row["ResultId"]): row["ResultValue"]
        for row in extra_rows
    }
    result_types = {
        (row["#TradeId"], row["ResultId"]): row["ResultType"]
        for row in extra_rows
    }
    for trade_id in manifest.source_trade_ids:
        for result_id in ("PricingConfigEngine", "PricingConfigModel",
                          "PricingConfigProductType"):
            assert result_types[(trade_id, result_id)] == "string"
    assert result_types[("FXFWD_EURUSD_10Y", "valueDate")] == "string"
    assert result_values[("FXFWD_EURUSD_10Y", "cashFlowResults[0]")] == (
        "1000000.000000000000 EUR @ 2026-03-02"
    )
    assert result_values[("FX_CALL_OPTION_EURUSD_10Y", "cashFlowResults[0]")] == (
        "0.359466984716  @ 2026-03-01"
    )


def test_manifest_formats_precomputed_populations_without_repricing(built, monkeypatch):
    assembly, forwards, options, _ = built
    from ingot.adapters.report_inputs import exposure_fx_forward, exposure_fx_option
    from ingot.adapters import ore_exposure_market

    def unexpected(*args, **kwargs):
        raise AssertionError("manifest must reuse the supplied populations and assembly")

    monkeypatch.setattr(ore_exposure_market, "assemble_exposure_market", unexpected)
    monkeypatch.setattr(exposure_fx_forward, "populate_exposure_fx_forward_additional_results", unexpected)
    monkeypatch.setattr(exposure_fx_option, "populate_exposure_fx_option_additional_results", unexpected)
    result = build_original_exposure_fx_deterministic_manifest(
        ORE, assembly=assembly, forward_population=forwards,
        option_population=options,
    )
    assert result.reports["npv.csv"].count("\n") == 6
    assert result.valuation_digest == built[3].valuation_digest


def test_manifest_rejects_population_from_another_source(built):
    assembly, forwards, options, _ = built
    wrong_hashes = tuple((name, "0" * 64) for name, _ in forwards.source_sha256)
    wrong = replace(forwards, source_sha256=wrong_hashes)
    with pytest.raises(ExposureFxManifestError, match="do not match the selected source market"):
        build_original_exposure_fx_deterministic_manifest(
            ORE, assembly=assembly, forward_population=wrong,
            option_population=options,
        )


def test_unsupported_artifact_requires_a_blocker():
    with pytest.raises(ValueError, match="blocker"):
        ExposureFxArtifactStatus("cashflow", "cashflow", True, UNSUPPORTED, ("flows.csv",))
    assert ExposureFxArtifactStatus("xva", "xva", False, INACTIVE).requested is False
