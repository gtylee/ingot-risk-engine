"""Report curves available on the selected ordinary pricing market."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.adapters.report_inputs.curvebuilding_credit import build_credit_series
from ingot.adapters.report_inputs.curvebuilding_inflation import build_inflation_series
from ingot.adapters.report_inputs.market_risk_ordinary_curve_sources import (
    build_ordinary_curve_source_dependencies,
)
from ingot.adapters.ore_market_selection import resolve_pricing_configuration
from ingot.adapters.risk_inputs.market_risk_ordinary_pricing import MarketRiskOrdinaryPricing
from ingot.adapters.risk_inputs.market_risk_source_identity import market_risk_source_sha256
from ingot.ore_definitions.curves import CurvesRequest, _grid, _selected_columns
from ingot.reports.curves import (
    CurveReportColumn, CurveReportCoverageRow, CurveReportValues,
    render_curve_coverage_csv, render_curves_csv, render_supported_curves_csv,
)


@dataclass(frozen=True, slots=True)
class MarketRiskOrdinaryCurvesReport:
    files: Mapping[str, str]
    supported_columns: tuple[str, ...]
    unsupported_columns: tuple[str, ...]
    grid_rows: int
    coverage_row_count: int
    full_report: bool
    blockers: tuple[str, ...]


def _sample_discount_values(curve, grid):
    """Sample a curve on the requested grid using its configured range policy."""
    values = []
    for _, day in grid:
        date = ql.Date(day.day, day.month, day.year)
        try:
            values.append(float(curve.discount(date)))
        except RuntimeError as exc:
            return None, (f"source curve cannot provide requested grid date {day.isoformat()} "
                          f"under its extrapolation policy: {exc}")
    return tuple(values), ""


def build_market_risk_ordinary_curves_report(
    source: str | Path, pricing: MarketRiskOrdinaryPricing,
) -> MarketRiskOrdinaryCurvesReport | None:
    """Sample selected curves present on, or built from, ordinary pricing sources.

    Missing columns stay explicit in a separate coverage file. This function
    never builds an Exposure market or a bumped sensitivity scenario.
    """
    entrypoint = Path(source).resolve()
    root = ET.parse(entrypoint).getroot()
    report_request = read_ore_report_request(root)
    analytic = report_request.active_by_name.get("curves")
    if analytic is None:
        return None
    curves = CurvesRequest.from_parameters(dict(analytic.parameters))
    if entrypoint != pricing.scope.entrypoint:
        raise ValueError("curves report source differs from the ordinary pricing source")
    actual_hashes = dict(market_risk_source_sha256(pricing.scope))
    if actual_hashes != dict(pricing.source_sha256):
        raise ValueError("ordinary pricing source changed before curves reporting")

    selected = _selected_columns(
        pricing.scope.request.market_config_file.read_bytes(), curves.configuration,
        allow_empty_sections=True)
    grid = _grid(pricing.result.context.asof, curves)
    curve_roles = pricing.pricing_market.provenance
    source_receipt = tuple(sorted(pricing.source_sha256.items()))
    columns: list[CurveReportColumn] = []
    coverage: list[CurveReportCoverageRow] = []
    blockers: list[str] = []
    market = pricing.pricing_market
    source_curves = build_ordinary_curve_source_dependencies(
        pricing, selected, curves.configuration)
    credit_values: Mapping[str, tuple[float, ...]] = {}
    credit_blockers: Mapping[str, str] = {}
    inflation_values: Mapping[str, tuple[float, ...]] = {}
    inflation_blockers: Mapping[str, str] = {}
    credits = tuple(item for item in selected if item[0] == "credit")
    inflations = tuple(item for item in selected if item[0] == "inflation")
    if credits or inflations:
        request = pricing.scope.request
        report_role = resolve_pricing_configuration(request.market_config_file,
                                                    curves.configuration)
        yields: dict[str, object] = dict(source_curves.curves)
        try:
            credit_values, credit_blockers, _ = build_credit_series(
                selected, curve_config=request.curve_config_file.read_bytes(),
                conventions=request.conventions_file.read_bytes(),
                market_data=request.market_data_file.read_bytes(),
                pricing_role=report_role, yields=yields,
                asof=pricing.result.context.asof, grid=grid,
                # SpreadCDS uses the source-faithful ORE survival-node
                # bootstrap; its native 240-date report gate is covered by
                # the public MarketRisk rates/FX acceptance test.
                supported_types=frozenset({"HazardRate", "SpreadCDS"}),
                supported_spread_cds_references=frozenset({"Default/USD/BANK_SR_USD"}),
            )
        except (ValueError, RuntimeError, KeyError, UnicodeDecodeError) as exc:
            credit_blockers = {reference: f"selected credit curve builder failed: {exc}"
                               for _, _, reference in credits}
        if inflations:
            if request.fixing_data_file is None:
                inflation_blockers = {
                    reference: "selected inflation curve requires a fixing data source"
                    for _, _, reference in inflations
                }
            else:
                try:
                    inflation = build_inflation_series(
                        selected, curve_config=request.curve_config_file.read_bytes(),
                        conventions=request.conventions_file.read_bytes(),
                        market_data_path=request.market_data_file,
                        fixing_data=request.fixing_data_file.read_bytes(), yields=yields,
                        asof=pricing.result.context.asof, grid=grid,
                        provenance=sha256(repr(source_receipt).encode()).hexdigest(),
                    )
                    inflation_values, inflation_blockers = inflation.values, inflation.blockers
                except (ValueError, RuntimeError, KeyError, UnicodeDecodeError) as exc:
                    inflation_blockers = {
                        reference: f"selected inflation curve builder failed: {exc}"
                        for _, _, reference in inflations
                    }
    for role, name, reference in selected:
        curve = None
        reason = ""
        provenance = None
        if role == "discount":
            curve = market.discount_curves.get(name)
            provenance = curve_roles.get(f"discount:{name}")
            if curve is None:
                curve = source_curves.curves.get(reference)
                if reference not in source_curves.quote_sha256:
                    reason = "selected discount curve is not built in the ordinary market or verified source slice"
        elif role == "index":
            curve = market.forwarding_curves.get(name)
            provenance = curve_roles.get(f"forward:{name}")
            if curve is None:
                curve = source_curves.curves.get(reference)
        elif role == "yield":
            curve = source_curves.curves.get(reference)
            if reference not in source_curves.quote_sha256:
                reason = "selected Yield curve is not built in the ordinary market or verified source slice"
        elif role == "credit":
            values = credit_values.get(reference)
            if values is not None:
                columns.append(CurveReportColumn(name, values))
                coverage.append(CurveReportCoverageRow(role, name, reference, True, "", source_receipt))
                continue
            reason = credit_blockers.get(
                reference, "selected default curve is not constructed from selected pricing sources")
        elif role == "inflation":
            values = inflation_values.get(reference)
            if values is not None:
                columns.append(CurveReportColumn(name, values))
                coverage.append(CurveReportCoverageRow(role, name, reference, True, "", source_receipt))
                continue
            reason = inflation_blockers.get(
                reference, "selected inflation curve is not constructed from selected pricing sources")
        else:
            reason = f"{role} curve is outside the selected ordinary pricing market"
        if not reason and curve is None:
            reason = source_curves.blockers.get(
                reference, "curve is not constructed in the selected ordinary pricing market")
        if not reason:
            if reference in source_curves.quote_sha256:
                if not reference.startswith("Yield/"):
                    reason = "source-built report curve is not a selected Yield reference"
            elif (not isinstance(provenance, Mapping)
                    or provenance.get("market_role") != "pricing"
                    or provenance.get("selected_configuration") != curves.configuration
                    or provenance.get("curve_id") != reference.rsplit("/", 1)[-1]
                    or not reference.startswith("Yield/")):
                reason = "selected curve reference does not match ordinary pricing provenance"
        if not reason:
            expected_asof = ql.Date(pricing.result.context.asof.day,
                                    pricing.result.context.asof.month,
                                    pricing.result.context.asof.year)
            if curve.referenceDate() != expected_asof:
                reason = "selected curve reference date differs from the ordinary pricing as-of"
        if reason:
            blockers.append(f"{role} {name} ({reference}): {reason}")
            columns.append(CurveReportColumn(name, None, reason))
            coverage.append(CurveReportCoverageRow(role, name, reference, False, reason))
            continue

        values, sampling_reason = _sample_discount_values(curve, grid)
        if sampling_reason:
            blockers.append(f"{role} {name} ({reference}): {sampling_reason}")
            columns.append(CurveReportColumn(name, None, sampling_reason))
            coverage.append(CurveReportCoverageRow(role, name, reference, False,
                                                   sampling_reason))
            continue
        columns.append(CurveReportColumn(name, values))
        column_sources = source_receipt
        quote_digest = source_curves.quote_sha256.get(reference)
        if quote_digest:
            column_sources += ((f"selectedCurveQuoteIds:{reference}", quote_digest),)
        coverage.append(CurveReportCoverageRow(role, name, reference, True, "", column_sources))

    report = CurveReportValues(grid, tuple(columns))
    full = not blockers
    output = Path(curves.output_file_name)
    if output.name != str(output):
        raise ValueError("curves output must be a plain filename")
    if full:
        files = {curves.output_file_name: render_curves_csv(report)}
    else:
        files = {}
        if any(column.values is not None for column in columns):
            files[f"{output.stem}_supported.csv"] = render_supported_curves_csv(report)
            files[f"{output.stem}_coverage.csv"] = render_curve_coverage_csv(tuple(coverage))

    if dict(market_risk_source_sha256(pricing.scope)) != dict(pricing.source_sha256):
        raise ValueError("MarketRisk source changed during ordinary curves reporting")
    return MarketRiskOrdinaryCurvesReport(
        files, tuple(column.name for column in columns if column.values is not None),
        tuple(column.name for column in columns if column.values is None), len(grid),
        len(coverage), full,
        tuple(blockers),
    )


__all__ = ["MarketRiskOrdinaryCurvesReport", "build_market_risk_ordinary_curves_report"]
