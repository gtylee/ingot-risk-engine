"""Resolve raw FX trade order and assemble report rows from computed results."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

from ingot.adapters.ore_exposure_errors import ExposureMarketAssemblyError
from ingot.adapters.ore_exposure_market_types import (
    ExposureMarketAssembly,
)
from ingot.adapters.report_inputs.exposure_fx_source import (
    _market_fx_to_base, _source_fx_options, _validate_source_portfolio,
)
from ingot.adapters.report_inputs.exposure_fx_types import (
    ExposureFxAdditionalResultsPopulation, ExposureFxOptionPopulation,
)
from ingot.adapters.report_inputs.exposure_fx_manifest_types import ExposureFxManifestError
from ingot.domain import RunRequest, ValuationContext
from ingot.ore_definitions.npv import NpvReportConfig
from ingot.reports.additional_result_schema import AdditionalTradeResults
from ingot.reports.additional_result_values import AdditionalCashflowResult
from ingot.reports.ore_csv_schema import _maturity_time
from ingot.reports.ore_npv import OreNpvReportRow


@dataclass(frozen=True, slots=True)
class ExposureFxReportRows:
    """Source-ordered NPV/additional rows and embedded cashflow diagnostics."""

    source_sha256: Mapping[str, str]
    trade_ids: tuple[str, ...]
    npv_rows: tuple[OreNpvReportRow, ...]
    additional_result_rows: tuple[AdditionalTradeResults, ...]
    cashflow_results: Mapping[str, tuple[AdditionalCashflowResult, ...]]

    def __post_init__(self) -> None:
        hashes = dict(self.source_sha256)
        trade_ids = tuple(self.trade_ids)
        npv_rows = tuple(self.npv_rows)
        result_rows = tuple(self.additional_result_rows)
        cashflows = {key: tuple(value) for key, value in self.cashflow_results.items()}
        if (not hashes or len(trade_ids) != len(set(trade_ids))
                or tuple(row.trade_id for row in npv_rows) != trade_ids
                or {row.trade_id for row in result_rows} != set(trade_ids)
                or set(cashflows) != set(trade_ids)):
            raise ExposureFxManifestError("FX source report rows do not cover the raw trade order")
        object.__setattr__(self, "source_sha256", MappingProxyType(hashes))
        object.__setattr__(self, "trade_ids", trade_ids)
        object.__setattr__(self, "npv_rows", npv_rows)
        object.__setattr__(self, "additional_result_rows", result_rows)
        object.__setattr__(self, "cashflow_results", MappingProxyType(cashflows))


def _run_request(source: Path, assembly: ExposureMarketAssembly,
                 config: NpvReportConfig) -> RunRequest:
    try:
        root = ET.parse(source).getroot()
    except (OSError, ET.ParseError) as exc:
        raise ExposureFxManifestError("cannot read original FX entrypoint") from exc
    if config.base_currency is None:
        raise ExposureFxManifestError("original FX NPV report has no baseCurrency")
    files = assembly.source_files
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
        ore_file=source, source_files=files,
    )


def _source_order(source: Path, assembly: ExposureMarketAssembly,
                  expected_ids: set[str]) -> tuple[tuple[str, str], ...]:
    try:
        root = ET.parse(assembly.source_files["portfolioFile"]).getroot()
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


def _npv_rows(source_order, forwards, forward_population,
              option_terms, option_population, asof: date) -> tuple[OreNpvReportRow, ...]:
    valuations = {row.trade_id: row for row in forward_population.pricing.valuations}
    options = {row.trade_id: row for row in option_population.evaluations}
    terms_by_id = {row.trade_id: row for row in option_terms}
    rows = []
    for trade_id, trade_type in source_order:
        if trade_type == "FxForward":
            value, trade = valuations.get(trade_id), forwards.get(trade_id)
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
            factor = _market_fx_to_base(option_population.market, terms.sold_currency)
            rows.append(OreNpvReportRow(
                trade_id, trade_type, terms.maturity, _maturity_time(asof, terms.maturity),
                value.npv_local, value.npv_currency, value.npv_base,
                option_population.market.base_currency,
                terms.sold_amount, terms.sold_currency, terms.sold_amount * factor,
                terms.netting_set, terms.counterparty,
            ))
    return tuple(rows)


def build_exposure_fx_report_rows(
    source: Path,
    assembly: ExposureMarketAssembly,
    config: NpvReportConfig,
    forward_population: ExposureFxAdditionalResultsPopulation,
    option_population: ExposureFxOptionPopulation,
) -> ExposureFxReportRows:
    """Bind existing typed FX results to raw source trade metadata and order."""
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
        option_terms, option_digest = _source_fx_options(request)
    except ValueError as exc:
        raise ExposureFxManifestError("cannot resolve source FX portfolio terms") from exc
    if portfolio_digest != option_digest or portfolio_digest != expected_sources["portfolio"]:
        raise ExposureFxManifestError("FX forward and option source portfolios differ")
    expected_ids = set(forward_terms) | {item.trade_id for item in option_terms}
    source_order = _source_order(source, assembly, expected_ids)
    if ({item.trade_id for item in forward_population.pricing.valuations} != set(forward_terms)
            or {item.trade_id for item in option_population.evaluations}
            != {item.trade_id for item in option_terms}):
        raise ExposureFxManifestError("precomputed FX populations do not cover source product groups")

    grouped_results = tuple(forward_population.rows) + tuple(option_population.rows)
    result_by_id = {row.trade_id: row for row in grouped_results}
    if set(result_by_id) != expected_ids or len(grouped_results) != len(expected_ids):
        raise ExposureFxManifestError("additional results do not cover every original FX trade")
    result_rows = tuple(result_by_id[trade_id] for trade_id, _ in source_order)
    cashflows = {
        trade_id: tuple(result_by_id[trade_id].instrument_results.get("cashFlowResults", ()))
        for trade_id, _ in source_order
    }
    return ExposureFxReportRows(
        expected_sources, tuple(item[0] for item in source_order),
        _npv_rows(source_order, forward_terms, forward_population, option_terms,
                  option_population, assembly.asof),
        result_rows, cashflows,
    )
