"""Source-selected curves-report coverage for represented ORE markets.

This module samples market curves from the full selected source report closure.
A complete curves.csv is available only when every object in
the original selected configuration is present; this inspection never emits a
partial ORE report.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.report_inputs.original_curve_sources import build_original_curve_source_values
from ingot.adapters.report_inputs.source_cpi_calibration import SourceCpiCalibration
from ingot.ore_definitions.curves import (
    CurvesRequest, UnsupportedCurvesReport, _grid, _selected_columns,
)
from ingot.reports.curves import (
    CurveReportColumn, CurveReportValues, CurveReportCoverageRow,
    render_curve_coverage_csv, render_supported_curves_csv,
)


ORE_SOURCE_COMMIT = "bf423b2bfe863914618ff8062a28c58038a0d0ab"
_MPOR_ORE_SHA256 = "c126695d4d6bccd15d071c04b480182fd0fda237221f4ed8e30726f525cdf305"


def _valid_hashes(hashes: tuple[tuple[str, str], ...]) -> bool:
    return (bool(hashes) and len({name for name, _ in hashes}) == len(hashes)
            and all(name and len(digest) == 64
                    and all(character in "0123456789abcdef" for character in digest)
                    for name, digest in hashes))


@dataclass(frozen=True, slots=True)
class CurvesColumnCoverage:
    role: str
    name: str
    reference: str
    values: tuple[float, ...] | None
    source_hashes: tuple[tuple[str, str], ...]
    blocker: str = ""

    def __post_init__(self) -> None:
        if self.role not in {"discount", "yield", "index", "inflation", "credit"}:
            raise ValueError("unknown ORE curves-report role")
        if not self.name or not self.reference:
            raise ValueError("curves-report column identity is incomplete")
        hashes = tuple(self.source_hashes)
        if self.values is None:
            if not self.blocker or hashes:
                raise ValueError("unsupported curves column needs a blocker and no computed-source claim")
        else:
            values = tuple(float(value) for value in self.values)
            if (self.blocker or not _valid_hashes(hashes)
                    or any(not isfinite(value) or value <= 0 for value in values)):
                raise ValueError("computed curves column needs finite positive values and source hashes")
            object.__setattr__(self, "values", values)
        object.__setattr__(self, "source_hashes", hashes)

    @property
    def computed(self) -> bool:
        return self.values is not None


@dataclass(frozen=True, slots=True)
class OriginalCurvesReportCoverage:
    case_id: str
    asof: date
    request: CurvesRequest
    grid: tuple[tuple[str, date], ...]
    columns: tuple[CurvesColumnCoverage, ...]
    source_hashes: tuple[tuple[str, str], ...]
    market_calibration_blocker: str = ""
    inflation_calibrations: tuple[SourceCpiCalibration, ...] = ()

    def __post_init__(self) -> None:
        if not self.case_id or not isinstance(self.request, CurvesRequest):
            raise ValueError("coverage must identify the configured source curves request")
        grid = tuple(self.grid)
        columns = tuple(self.columns)
        hashes = tuple(self.source_hashes)
        if (not grid or not columns or any(not isinstance(c, CurvesColumnCoverage) for c in columns)
                or len({column.name for column in columns}) != len(columns)
                or any(not isinstance(tenor, str) or not tenor or not isinstance(sampled, date)
                       for tenor, sampled in grid)
                or any(right[1] <= left[1] for left, right in zip(grid, grid[1:]))
                or not _valid_hashes(hashes)
                or any(column.values is not None and len(column.values) != len(grid)
                       for column in columns)
                or any(column.computed and column.source_hashes != hashes for column in columns)):
            raise ValueError("original curves coverage manifest is incomplete")
        calibrations = tuple(self.inflation_calibrations)
        selected_cpi = {col.reference for col in columns if col.role == "inflation" and col.computed}
        if (not self.request.output_todays_market_calibration and calibrations
                or any(not isinstance(item, SourceCpiCalibration)
                       or item.reference not in selected_cpi for item in calibrations)):
            raise ValueError("CPI calibration evidence differs from the selected curves report")
        object.__setattr__(self, "inflation_calibrations", calibrations)
        if self.request.output_todays_market_calibration and not self.market_calibration_blocker:
            raise ValueError("requested market-calibration report needs an explicit capability result")
        if not self.request.output_todays_market_calibration and self.market_calibration_blocker:
            raise ValueError("unrequested market-calibration report cannot have a blocker")
        object.__setattr__(self, "grid", grid)
        object.__setattr__(self, "columns", columns)
        object.__setattr__(self, "source_hashes", hashes)

    @property
    def supported_column_names(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns if column.computed)

    @property
    def blocked_columns(self) -> tuple[CurvesColumnCoverage, ...]:
        return tuple(column for column in self.columns if not column.computed)

    @property
    def blockers(self) -> tuple[str, ...]:
        column_blockers = tuple(
            f"{column.role} {column.name} ({column.reference}): {column.blocker}"
            for column in self.blocked_columns)
        if self.market_calibration_blocker:
            return column_blockers + (self.market_calibration_blocker,)
        return column_blockers

    @property
    def complete_curves_csv_available(self) -> bool:
        return not self.blocked_columns

    @property
    def complete_original_request_available(self) -> bool:
        return self.complete_curves_csv_available and not self.market_calibration_blocker

    @property
    def report_values(self) -> CurveReportValues:
        """Return generic values for the report renderer, without source metadata."""
        return CurveReportValues(self.grid, tuple(
            CurveReportColumn(column.name, column.values, column.blocker)
            for column in self.columns))


def _setup_parameter(root: ET.Element, key: str) -> str:
    found = root.findall(f"./Setup/Parameter[@name='{key}']")
    if len(found) != 1 or not (found[0].text or "").strip():
        raise UnsupportedCurvesReport(f"original ORE Setup {key} is missing or ambiguous")
    return (found[0].text or "").strip()


def _sample_curve(curves: tuple[ql.YieldTermStructure, ...], grid: tuple[tuple[str, date], ...],
                  asof: date) -> tuple[float, ...]:
    if not curves:
        raise ValueError("verified source curve candidates are required")
    expected_asof = ql.Date(asof.day, asof.month, asof.year)
    all_values = []
    for curve in curves:
        if curve.referenceDate() != expected_asof:
            raise ValueError("verified source curve reference date differs from raw ore.xml")
        values = tuple(float(curve.discount(ql.Date(day.day, day.month, day.year), True))
                       for _, day in grid)
        if any(not isfinite(value) or value <= 0 for value in values):
            raise ValueError("verified source curve produced an invalid discount factor")
        all_values.append(values)
    first = all_values[0]
    if any(any(abs(value - first[index]) > 1e-13 for index, value in enumerate(values))
           for values in all_values[1:]):
        raise ValueError("same source curve reference resolved to conflicting market objects")
    return first


def inspect_original_curves_report(
    ore_xml_path: str | Path | ExposureMarketAssembly, *, capture_cpi_evidence: bool = False,
) -> OriginalCurvesReportCoverage:
    """Inspect one of the six original cases using only verified raw builders.

    The returned object can carry values for source-built curve columns even
    when the full report remains blocked. Generic CSV rendering refuses to
    emit partial output.
    """
    assembly = ore_xml_path if isinstance(ore_xml_path, ExposureMarketAssembly) else None
    entrypoint = (assembly.entrypoint if assembly is not None
                  else Path(ore_xml_path).resolve())
    case_id = f"{entrypoint.parent.parent.name}/{entrypoint.name}"
    if assembly is None and case_id != "ExposureWithCollateral/ore_mpor.xml":
        assembly = assemble_exposure_market(entrypoint)
        return inspect_original_curves_report(assembly, capture_cpi_evidence=capture_cpi_evidence)

    if assembly is not None:
        if case_id == "ExposureWithCollateral/ore_mpor.xml":
            raise UnsupportedCurvesReport("ExposureWithCollateral has no reusable Exposure market assembly")
        assembly.assert_sources_unchanged()
        request = assembly.curves_request
        if assembly.curve_request_error:
            raise UnsupportedCurvesReport(assembly.curve_request_error)
        if request is None:
            raise UnsupportedCurvesReport(
                "curves analytic is not active")
        asof = assembly.asof
        selected = assembly.curve_columns
        source_hashes: dict[str, str] = {
            "ore.xml": assembly.source_sha256["oreXml"],
            "marketConfigFile": assembly.source_sha256["marketConfigFile"],
        }
        source_hashes.update(assembly.source_sha256)
        builder_blocker = ""
    else:
        ore_bytes = entrypoint.read_bytes()
        try:
            root = ET.fromstring(ore_bytes)
        except ET.ParseError as exc:
            raise UnsupportedCurvesReport("invalid original ORE XML") from exc
        if root.tag != "ORE":
            raise UnsupportedCurvesReport("ORE root is required")
        ore_digest = sha256(ore_bytes).hexdigest()
        if ore_digest != _MPOR_ORE_SHA256:
            raise UnsupportedCurvesReport("modified ExposureWithCollateral ore_mpor.xml is unsupported")
        request = CurvesRequest.from_ore_xml(ore_bytes)
        try:
            asof = date.fromisoformat(_setup_parameter(root, "asofDate"))
        except ValueError as exc:
            raise UnsupportedCurvesReport("original ORE asofDate must be ISO calendar date") from exc
        market_path = (entrypoint.parent / _setup_parameter(root, "marketConfigFile")).resolve()
        if market_path.is_symlink() or not market_path.is_file():
            raise UnsupportedCurvesReport("original selected market configuration must be a raw file")
        market_xml = market_path.read_bytes()
        selected = _selected_columns(market_xml, request.configuration)
        source_hashes = {"ore.xml": ore_digest,
                         "marketConfigFile": sha256(market_xml).hexdigest()}
        builder_blocker = (
            "no verified ExposureWithCollateral market builder exists for this original input")

    grid = _grid(asof, request)

    infl_calibrations = ()
    if assembly is not None:
        built = build_original_curve_source_values(
            assembly, selected, grid,
            capture_cpi_evidence=capture_cpi_evidence and request.output_todays_market_calibration,
        )
        infl_calibrations = built.inflation_calibrations
        candidates, credit = built.yields, built.credit_series
        inflation, source_blockers = built.inflation_series, built.blockers
        assembly.assert_sources_unchanged()
    else:
        candidates, credit, inflation, source_blockers = {}, {}, {}, {}
    hashes = tuple(sorted(source_hashes.items()))
    columns: list[CurvesColumnCoverage] = []
    for role, name, reference in selected:
        reason = ""
        values = None
        if role == "credit" and reference in credit:
            values = credit[reference]
        elif role == "inflation":
            if reference.split("/")[1:2] != [name]:
                reason = "selected zero-inflation index name differs from its physical reference"
            elif reference in inflation:
                values = inflation[reference]
            else:
                reason = (source_blockers.get(reference) or builder_blocker
                          or "selected zero-inflation index was not built")
        elif reference in source_blockers or reference not in candidates:
            reason = source_blockers.get(reference) or builder_blocker or "selected curve object is not built"
        else:
            try:
                values = _sample_curve((candidates[reference],), grid, asof)
            except (TypeError, ValueError, RuntimeError) as exc:
                reason = str(exc)
        column_hashes = hashes if values is not None else ()
        columns.append(CurvesColumnCoverage(role, name, reference, values,
                                            column_hashes, reason))
    calibration_blocker = (
        "requested today's-market calibration companion is incomplete: full yield helper cashflows, inflation and other market object calibration remain unsupported"
        if request.output_todays_market_calibration else "")
    return OriginalCurvesReportCoverage(case_id, asof, request, grid, tuple(columns),
                                        hashes, calibration_blocker, infl_calibrations)


def render_original_curve_diagnostics(coverage: OriginalCurvesReportCoverage) -> Mapping[str, str]:
    """Publish explicitly named computed subset and coverage, not fake curves.csv."""
    if not isinstance(coverage, OriginalCurvesReportCoverage):
        raise TypeError("typed original curves coverage is required")
    if coverage.complete_curves_csv_available or not coverage.supported_column_names:
        return {}
    output = Path(coverage.request.output_file_name)
    if output.name != str(output) or output.suffix != ".csv":
        raise ValueError("curve diagnostic requires a safe configured CSV filename")
    return {
        f"{output.stem}_supported.csv": render_supported_curves_csv(coverage.report_values),
        f"{output.stem}_coverage.csv": render_curve_coverage_csv(tuple(
            CurveReportCoverageRow(c.role, c.name, c.reference, c.computed, c.blocker,
                                   c.source_hashes) for c in coverage.columns)),
    }


__all__ = [
    "ORE_SOURCE_COMMIT", "CurvesColumnCoverage",
    "OriginalCurvesReportCoverage", "inspect_original_curves_report",
    "render_original_curve_diagnostics",
]
