"""Deterministic report manifest for the raw original Exposure FX request.

The manifest composes already computed forward and option populations. It does
not invoke pricing or write to the source output directory.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

from ingot.adapters.ore_exposure_market_types import (
    ExposureMarketAssembly, ExposureMarketAssemblyError,
)
from ingot.adapters.report_inputs.exposure_fx_source import (
    _market_fx_to_base, _source_fx_options, _validate_source_portfolio,
)
from ingot.adapters.report_inputs.exposure_fx_types import (
    ExposureFxAdditionalResultsPopulation,
    ExposureFxOptionPopulation,
)
from ingot.adapters.report_inputs.original_curves import (
    OriginalCurvesReportCoverage, UnsupportedCurvesReport,
    inspect_original_curves_report,
)
from ingot.domain import RunRequest, ValuationContext
from ingot.ore_definitions.npv import NpvXmlError, parse_npv_report_config
from ingot.reports.additional_result_schema import AdditionalTradeResults
from ingot.reports.additional_result_serialization import (
    ADDITIONAL_RESULTS_FILENAME, render_configured_additional_results,
)
from ingot.reports.additional_result_values import AdditionalCashflowResult
from ingot.reports.curves import render_curves_csv
from ingot.reports.ore_csv_schema import _maturity_time
from ingot.reports.ore_npv import (
    OreNpvNumberFormat, OreNpvReportRow, render_ore_npv_report,
)
from ingot.reports.ore_request import OreReportRequestError
from ingot.adapters.report_inputs.ore_request import read_ore_report_request


COMPLETE = "COMPLETE"
UNSUPPORTED = "UNSUPPORTED"
INACTIVE = "INACTIVE"


class ExposureFxManifestError(ValueError):
    """A raw Exposure FX report manifest cannot be source-bound or complete."""


@dataclass(frozen=True, slots=True)
class ExposureFxArtifactStatus:
    """Requested report files and their computed or blocked state."""

    name: str
    analytic: str
    requested: bool
    status: str
    output_files: tuple[str, ...] = ()
    row_count: int | None = None
    blockers: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        files, blockers = tuple(self.output_files), tuple(self.blockers)
        if (not self.name or not self.analytic
                or self.status not in {COMPLETE, UNSUPPORTED, INACTIVE}
                or len(set(files)) != len(files)
                or any(not _safe_relative_file(item) for item in files)):
            raise ValueError("FX artifact status has invalid identity or output files")
        if self.status == COMPLETE:
            if (not self.requested or len(files) != 1
                    or isinstance(self.row_count, bool)
                    or not isinstance(self.row_count, int) or self.row_count < 0 or blockers):
                raise ValueError("complete FX artifact needs one output and a row count")
        elif self.status == UNSUPPORTED:
            if not self.requested or self.row_count is not None or not blockers:
                raise ValueError("unsupported FX artifact needs a request and blockers")
        elif self.requested or files or self.row_count is not None or blockers:
            raise ValueError("inactive FX artifact cannot claim requested output")
        object.__setattr__(self, "output_files", files)
        object.__setattr__(self, "blockers", blockers)


@dataclass(frozen=True, slots=True)
class ExposureFxDeterministicReportManifest:
    """Source-bound available reports plus explicit status for all FX requests."""

    source_entrypoint_sha256: str
    market_source_sha256: Mapping[str, str]
    valuation_digest: str
    reports: Mapping[str, str]
    artifacts: tuple[ExposureFxArtifactStatus, ...]
    requested_analytics: tuple[str, ...]
    source_trade_ids: tuple[str, ...]
    npv_rows: tuple[OreNpvReportRow, ...]
    additional_result_rows: tuple[AdditionalTradeResults, ...]
    cashflow_results: Mapping[str, tuple[AdditionalCashflowResult, ...]]
    curve_coverage: OriginalCurvesReportCoverage | None
    scope: str = "original Exposure FX ordinary deterministic reports; no simulation/XVA parity"

    def __post_init__(self) -> None:
        reports = dict(self.reports)
        artifacts, requested = tuple(self.artifacts), tuple(self.requested_analytics)
        trade_ids, npv_rows = tuple(self.source_trade_ids), tuple(self.npv_rows)
        extra_rows = tuple(self.additional_result_rows)
        cashflow_results = {key: tuple(value) for key, value in self.cashflow_results.items()}
        if (not _valid_digest(self.source_entrypoint_sha256)
                or not _valid_digest(self.valuation_digest)
                or not self.market_source_sha256
                or any(not name or not _valid_digest(digest)
                       for name, digest in self.market_source_sha256.items())
                or len({item.name for item in artifacts}) != len(artifacts)
                or len(set(requested)) != len(requested)
                or len(trade_ids) != len(set(trade_ids)) or not trade_ids
                or tuple(row.trade_id for row in npv_rows) != trade_ids
                or {row.trade_id for row in extra_rows} != set(trade_ids)
                or set(cashflow_results) != set(trade_ids)
                or any(not isinstance(item, AdditionalCashflowResult)
                       for values in cashflow_results.values() for item in values)
                or not self.scope):
            raise ValueError("FX deterministic manifest provenance or row identities are invalid")
        complete_file_rows = tuple(
            name for item in artifacts if item.status == COMPLETE for name in item.output_files
        )
        requested_file_rows = tuple(
            name for item in artifacts if item.requested for name in item.output_files
        )
        if (len(complete_file_rows) != len(set(complete_file_rows))
                or len(requested_file_rows) != len(set(requested_file_rows))
                or set(complete_file_rows) != set(reports)):
            raise ValueError("FX generated files differ from complete artifact statuses")
        represented = {item.analytic for item in artifacts if item.requested}
        if represented != set(requested):
            raise ValueError("FX manifest does not cover every active analytic")
        if any(not _safe_relative_file(name) or not isinstance(content, str)
               for name, content in reports.items()):
            raise ValueError("FX report names or contents are invalid")
        object.__setattr__(self, "market_source_sha256",
                           MappingProxyType(dict(self.market_source_sha256)))
        object.__setattr__(self, "reports", MappingProxyType(reports))
        object.__setattr__(self, "artifacts", artifacts)
        object.__setattr__(self, "requested_analytics", requested)
        object.__setattr__(self, "source_trade_ids", trade_ids)
        object.__setattr__(self, "npv_rows", npv_rows)
        object.__setattr__(self, "additional_result_rows", extra_rows)
        object.__setattr__(self, "cashflow_results", MappingProxyType(cashflow_results))

    @property
    def requested_artifacts_complete(self) -> bool:
        return all(item.status == COMPLETE for item in self.artifacts if item.requested)


def _valid_digest(value: str) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def _safe_relative_file(value: str) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    path = Path(value)
    return not path.is_absolute() and ".." not in path.parts and path.name == value


def _output_file(analytic, parameter: str, default: str) -> str:
    value = analytic.parameter(parameter, default) or default
    if not _safe_relative_file(value):
        raise ExposureFxManifestError(f"unsafe {analytic.name} output file {value!r}")
    return value


def _configured_file(analytic, parameter: str) -> tuple[str, ...]:
    value = analytic.parameter(parameter, "")
    if not value:
        return ()
    if not _safe_relative_file(value):
        raise ExposureFxManifestError(f"unsafe {analytic.name} output file {value!r}")
    return (value,)


def _artifact(name: str, analytic: str, requested: bool, output_files=(), *,
              row_count: int | None = None, blockers=()) -> ExposureFxArtifactStatus:
    if not requested:
        return ExposureFxArtifactStatus(name, analytic, False, INACTIVE)
    if blockers:
        return ExposureFxArtifactStatus(
            name, analytic, True, UNSUPPORTED, tuple(output_files), None, tuple(blockers),
        )
    if row_count is None:
        raise ExposureFxManifestError(f"complete FX artifact {name} needs a row count")
    return ExposureFxArtifactStatus(name, analytic, True, COMPLETE, tuple(output_files), row_count)


def _add_report(reports: dict[str, str], name: str, content: str) -> None:
    if name in reports:
        raise ExposureFxManifestError(f"multiple requested reports use the output file {name!r}")
    reports[name] = content


def _run_request(source: Path, assembly: ExposureMarketAssembly, config) -> RunRequest:
    files = assembly.source_files
    try:
        root = ET.parse(source).getroot()
    except (OSError, ET.ParseError) as exc:
        raise ExposureFxManifestError("cannot read original FX entrypoint") from exc
    if config.base_currency is None:
        raise ExposureFxManifestError("original FX NPV report has no baseCurrency")
    return RunRequest(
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


def _source_order(source: Path, expected_ids: set[str]) -> tuple[tuple[str, str], ...]:
    try:
        root = ET.parse(source.parent / "portfolio_fx.xml").getroot()
    except (OSError, ET.ParseError) as exc:
        raise ExposureFxManifestError("cannot read original FX portfolio") from exc
    rows = []
    for node in root.findall("./Trade"):
        trade_id = (node.get("id") or "").strip()
        kind = (node.findtext("./TradeType") or "").strip()
        if not trade_id or kind not in {"FxForward", "FxOption"}:
            raise ExposureFxManifestError("original FX portfolio has an unsupported or unidentified trade")
        rows.append((trade_id, kind))
    ids = tuple(item[0] for item in rows)
    if len(ids) != len(set(ids)) or set(ids) != expected_ids:
        raise ExposureFxManifestError("typed FX results do not cover the original portfolio exactly")
    return tuple(rows)


def _npv_rows(source_order, forwards, forward_population, option_terms,
              option_population, asof) -> tuple[OreNpvReportRow, ...]:
    valuations = {row.trade_id: row for row in forward_population.pricing.valuations}
    options = {row.trade_id: row for row in option_population.evaluations}
    forward_terms = forwards
    terms_by_id = {row.trade_id: row for row in option_terms}
    rows = []
    for trade_id, trade_type in source_order:
        if trade_type == "FxForward":
            value, trade = valuations.get(trade_id), forward_terms.get(trade_id)
            if value is None or trade is None:
                raise ExposureFxManifestError(f"forward result is missing for {trade_id}")
            maturity = value.maturity
            rows.append(OreNpvReportRow(
                trade_id, trade_type, maturity, _maturity_time(asof, maturity),
                value.npv_local, value.npv_currency, value.npv_base,
                forward_population.pricing.context.base_currency,
                value.notional, value.notional_currency, value.notional_base,
                trade.netting_set, trade.counterparty,
            ))
        else:
            value, terms = options.get(trade_id), terms_by_id.get(trade_id)
            if value is None or terms is None:
                raise ExposureFxManifestError(f"option result is missing for {trade_id}")
            factor = _market_fx_to_base(option_population.market, terms.bought_currency)
            rows.append(OreNpvReportRow(
                trade_id, trade_type, value.expiry, _maturity_time(asof, value.expiry),
                value.npv_local, value.npv_currency, value.npv_base,
                option_population.market.base_currency,
                terms.bought_amount, terms.bought_currency, terms.bought_amount * factor,
                terms.netting_set, terms.counterparty,
            ))
    return tuple(rows)


def _source_hashes(assembly: ExposureMarketAssembly) -> dict[str, str]:
    try:
        return {
            "curveconfig": assembly.source_sha256["curveConfigFile"],
            "conventions": assembly.source_sha256["conventionsFile"],
            "market": assembly.source_sha256["marketDataFile"],
            "ore_fx": assembly.source_sha256["oreXml"],
            "portfolio": assembly.source_sha256["portfolioFile"],
            "pricingengine": assembly.source_sha256["pricingEnginesFile"],
        }
    except KeyError as exc:
        raise ExposureFxManifestError("FX market assembly is missing source provenance") from exc


def _curve_statuses(analytic, assembly, reports, statuses) -> OriginalCurvesReportCoverage | None:
    if analytic is None or not analytic.active:
        statuses.append(_artifact("curves", "curves", False))
        statuses.append(_artifact("market_calibration", "curves", False))
        return None
    output = _output_file(analytic, "outputFileName", "curves.csv")
    try:
        coverage = inspect_original_curves_report(assembly)
        curve_blockers = tuple(
            f"{column.role} {column.name} ({column.reference}): {column.blocker}"
            for column in coverage.blocked_columns
        )
        if curve_blockers:
            statuses.append(_artifact("curves", "curves", True, (output,), blockers=curve_blockers))
        else:
            text = render_curves_csv(coverage.report_values)
            _add_report(reports, output, text)
            statuses.append(_artifact("curves", "curves", True, (output,),
                                      row_count=len(coverage.grid)))
        calibration_files = (
            "todaysmarketcalibration.csv", "todaysmarketcalibration_cashflows.csv",
        )
        if coverage.request.output_todays_market_calibration:
            blocker = coverage.market_calibration_blocker or (
                "requested today's-market calibration report is unavailable",
            )
            blockers = (blocker,) if isinstance(blocker, str) else tuple(blocker)
            statuses.append(_artifact(
                "market_calibration", "curves", True, calibration_files,
                blockers=blockers,
            ))
        else:
            statuses.append(_artifact("market_calibration", "curves", False))
        return coverage
    except UnsupportedCurvesReport as exc:
        statuses.append(_artifact("curves", "curves", True, (output,), blockers=(str(exc),)))
        calibration_requested = analytic.parameter("outputTodaysMarketCalibration", "N") == "Y"
        if calibration_requested:
            statuses.append(_artifact(
                "market_calibration", "curves", True,
                ("todaysmarketcalibration.csv", "todaysmarketcalibration_cashflows.csv"),
                blockers=("curve request could not be inspected for calibration-report support",),
            ))
        else:
            statuses.append(_artifact("market_calibration", "curves", False))
        return None


def build_original_exposure_fx_deterministic_manifest(
    ore_xml: str | Path,
    *,
    assembly: ExposureMarketAssembly,
    forward_population: ExposureFxAdditionalResultsPopulation,
    option_population: ExposureFxOptionPopulation,
) -> ExposureFxDeterministicReportManifest:
    """Combine existing raw FX valuation populations into requested report files.

    The caller supplies one already-built market assembly and the two typed
    source-bound populations. This function only formats the computed results
    and checks capability for reports the FX adapters do not generate.
    """
    source = Path(ore_xml).resolve()
    try:
        raw = source.read_bytes()
        root = ET.fromstring(raw)
        report_request = read_ore_report_request(root)
        config = parse_npv_report_config(root)
    except (OSError, ET.ParseError, OreReportRequestError, NpvXmlError) as exc:
        raise ExposureFxManifestError("cannot parse original FX report request") from exc
    if (not isinstance(assembly, ExposureMarketAssembly)
            or assembly.entrypoint != source
            or not isinstance(forward_population, ExposureFxAdditionalResultsPopulation)
            or not isinstance(option_population, ExposureFxOptionPopulation)):
        raise ExposureFxManifestError("manifest requires matching precomputed FX source populations")
    if assembly.source_sha256.get("oreXml") != sha256(raw).hexdigest():
        raise ExposureFxManifestError("FX market assembly belongs to different entrypoint bytes")
    if not config.active or "npv" not in report_request.active_by_name:
        raise ExposureFxManifestError("original FX NPV analytic must be active")
    if config.base_currency is None or config.base_currency not in {"EUR", "USD"}:
        raise ExposureFxManifestError("original FX NPV baseCurrency is unsupported")

    expected_sources = _source_hashes(assembly)
    if (dict(forward_population.source_sha256) != expected_sources
            or dict(option_population.source_sha256) != expected_sources
            or forward_population.market.base_currency != config.base_currency
            or option_population.market.base_currency != config.base_currency):
        raise ExposureFxManifestError("FX populations do not match the selected source market or report base")
    try:
        assembly.assert_sources_unchanged()
    except ExposureMarketAssemblyError as exc:
        raise ExposureFxManifestError("FX market source changed after valuation") from exc

    request = _run_request(source, assembly, config)
    try:
        forward_terms, portfolio_digest = _validate_source_portfolio(request)
        option_terms, option_portfolio_digest = _source_fx_options(request)
    except ValueError as exc:
        raise ExposureFxManifestError("cannot resolve source FX portfolio terms") from exc
    if portfolio_digest != option_portfolio_digest or portfolio_digest != expected_sources["portfolio"]:
        raise ExposureFxManifestError("FX forward and option source portfolios differ")
    expected_ids = set(forward_terms) | {item.trade_id for item in option_terms}
    source_order = _source_order(source, expected_ids)
    if ({item.trade_id for item in forward_population.pricing.valuations} != set(forward_terms)
            or {item.trade_id for item in option_population.evaluations}
            != {item.trade_id for item in option_terms}):
        raise ExposureFxManifestError("precomputed FX populations do not cover source product groups")

    npv_analytic = report_request.by_name["npv"]
    npv_output = _output_file(npv_analytic, "outputFileName", "npv.csv")
    npv_rows = _npv_rows(
        source_order, forward_terms, forward_population, option_terms,
        option_population, assembly.asof,
    )
    reports: dict[str, str] = {}
    _add_report(reports, npv_output, render_ore_npv_report(
        npv_rows, number_format=OreNpvNumberFormat.SOURCE_FIXED,
    ))
    statuses: list[ExposureFxArtifactStatus] = [
        _artifact("npv", "npv", True, (npv_output,), row_count=len(npv_rows)),
    ]

    grouped_result_rows = tuple(forward_population.rows) + tuple(option_population.rows)
    result_by_id = {row.trade_id: row for row in grouped_result_rows}
    if set(result_by_id) != expected_ids or len(grouped_result_rows) != len(expected_ids):
        raise ExposureFxManifestError("additional results do not cover every original FX trade")
    result_rows = tuple(result_by_id[trade_id] for trade_id, _ in source_order)
    cashflow_results = {
        trade_id: tuple(result_by_id[trade_id].instrument_results.get("cashFlowResults", ()))
        for trade_id in (item[0] for item in source_order)
    }
    additional_requested = config.additional_results
    if additional_requested:
        extra_text = render_configured_additional_results(config, result_rows)
        _add_report(reports, ADDITIONAL_RESULTS_FILENAME, extra_text)
        statuses.append(_artifact(
            "additional_results", "npv", True, (ADDITIONAL_RESULTS_FILENAME,),
            row_count=max(0, len(extra_text.splitlines()) - 1),
        ))
    else:
        statuses.append(_artifact("additional_results", "npv", False))

    cashflow = report_request.by_name.get("cashflow")
    if cashflow is not None and cashflow.active:
        filename = _output_file(cashflow, "outputFileName", "flows.csv")
        statuses.append(_artifact(
            "cashflow", "cashflow", True, (filename,),
            blockers=(
                "the existing typed flows.csv report contract does not support FxForward or FxOption; "
                "embedded additional-results cashFlowResults are engine diagnostics, not ordinary cashflow rows",
            ),
        ))
    else:
        statuses.append(_artifact("cashflow", "cashflow", False))

    coverage = _curve_statuses(report_request.by_name.get("curves"), assembly, reports, statuses)

    simulation = report_request.by_name.get("simulation")
    if simulation is not None and simulation.active:
        files = (_configured_file(simulation, "cubeFile")
                 + _configured_file(simulation, "aggregationScenarioDataFileName"))
        statuses.append(_artifact(
            "simulation", "simulation", True, files,
            blockers=("the deterministic FX report inputs do not generate pathwise scenario or cube files",),
        ))
    else:
        statuses.append(_artifact("simulation", "simulation", False))

    xva = report_request.by_name.get("xva")
    if xva is not None and xva.active:
        files = (_configured_file(xva, "rawCubeOutputFile")
                 + _configured_file(xva, "netCubeOutputFile"))
        statuses.append(_artifact(
            "xva", "xva", True, files,
            blockers=("the original FX counterparty valuation cube and XVA processing are not implemented",),
        ))
        for parameter, name in (
            ("exposureProfiles", "xva_exposure_profiles"),
            ("exposureProfilesByTrade", "xva_exposure_profiles_by_trade"),
            ("cva", "xva_cva"),
        ):
            flag = xva.parameter(parameter, "N")
            if flag not in {"Y", "N"}:
                raise ExposureFxManifestError(f"xva/{parameter} has unsupported flag {flag!r}")
            if flag == "Y":
                statuses.append(_artifact(
                    name, "xva", True, blockers=(
                        f"source requests xva/{parameter}=Y, but the original FX XVA route does not produce this result",
                    ),
                ))
            else:
                statuses.append(_artifact(name, "xva", False))
    else:
        statuses.append(_artifact("xva", "xva", False))

    source_digest = sha256(raw).hexdigest()
    digest_payload = {
        "source_entrypoint_sha256": source_digest,
        "market_source_sha256": expected_sources,
        "reports": reports,
    }
    valuation_digest = sha256(json.dumps(
        digest_payload, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()
    return ExposureFxDeterministicReportManifest(
        source_digest, assembly.source_sha256, valuation_digest, reports,
        tuple(statuses), tuple(report_request.active_by_name),
        tuple(item[0] for item in source_order), npv_rows, result_rows,
        cashflow_results, coverage,
    )


__all__ = [
    "COMPLETE", "UNSUPPORTED", "INACTIVE", "ExposureFxManifestError",
    "ExposureFxArtifactStatus", "ExposureFxDeterministicReportManifest",
    "build_original_exposure_fx_deterministic_manifest",
]
