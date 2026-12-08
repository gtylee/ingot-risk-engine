"""Deterministic report artifacts for the raw Exposure CapFloor request.

Ordinary NPV and cashflow outputs use the source-market pricing ledger. The
simulation path inputs remain separate; supplied scenario marks are never used
to fill deterministic report fields.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
import xml.etree.ElementTree as ET

from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.product_inputs.raw_capfloor import read_raw_usd_capfloor_case
from ingot.adapters.report_inputs.exposure_capfloor_additional_results import (
    build_exposure_capfloor_additional_results,
)
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.adapters.report_inputs.original_curves import (
    OriginalCurvesReportCoverage, UnsupportedCurvesReport,
    inspect_original_curves_report, render_original_curve_diagnostics,
)
from ingot.adapters.report_inputs.exposure_capfloor_report_rows import (
    capfloor_cashflow_rows, capfloor_npv_report, render_capfloor_cashflows,
)
from ingot.ore_definitions.npv import parse_npv_report_config
from ingot.reports.additional_result_serialization import (
    ADDITIONAL_RESULTS_FILENAME, render_configured_additional_results,
)
from ingot.reports.curves import render_curves_csv


COMPLETE = "COMPLETE"
UNSUPPORTED = "UNSUPPORTED"
INACTIVE = "INACTIVE"


@dataclass(frozen=True, slots=True)
class ExposureCapFloorArtifactStatus:
    """Request status for one report or requested analytic artifact."""

    name: str
    analytic: str
    requested: bool
    status: str
    output_files: tuple[str, ...] = ()
    row_count: int | None = None
    blockers: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        files = tuple(self.output_files)
        blockers = tuple(self.blockers)
        if (not self.name or not self.analytic
                or self.status not in {COMPLETE, UNSUPPORTED, INACTIVE}
                or len(set(files)) != len(files)
                or any(not name or Path(name).is_absolute() or ".." in Path(name).parts
                       for name in files)):
            raise ValueError("cap/floor artifact status has invalid identity or paths")
        if self.status == COMPLETE:
            if (not self.requested or len(files) != 1
                    or isinstance(self.row_count, bool) or not isinstance(self.row_count, int)
                    or self.row_count < 0 or blockers):
                raise ValueError("complete cap/floor artifact needs one output and a row count")
        elif self.status == UNSUPPORTED:
            if not self.requested or self.row_count is not None or not blockers:
                raise ValueError("unsupported cap/floor artifact needs a request and blockers")
        elif self.requested or files or self.row_count is not None or blockers:
            raise ValueError("inactive cap/floor artifact cannot claim requested output")
        object.__setattr__(self, "output_files", files)
        object.__setattr__(self, "blockers", blockers)


@dataclass(frozen=True, slots=True)
class ExposureCapFloorDeterministicReportBundle:
    """Computed deterministic files plus explicit status for the XML request."""

    source_entrypoint_sha256: str
    market_source_sha256: Mapping[str, str]
    valuation_digest: str
    reports: Mapping[str, str]
    artifacts: tuple[ExposureCapFloorArtifactStatus, ...]
    requested_analytics: tuple[str, ...]
    curve_coverage: OriginalCurvesReportCoverage | None
    scope: str = "original Exposure CapFloor ordinary deterministic reports; no simulation/XVA parity"

    def __post_init__(self) -> None:
        reports = dict(self.reports)
        artifacts = tuple(self.artifacts)
        requested = tuple(self.requested_analytics)
        if (any(len(value) != 64 for value in
                (self.source_entrypoint_sha256, self.valuation_digest))
                or any(not name or len(digest) != 64
                       for name, digest in self.market_source_sha256.items())
                or len({item.name for item in artifacts}) != len(artifacts)
                or len(set(requested)) != len(requested)
                or not self.scope):
            raise ValueError("cap/floor deterministic artifact manifest is incomplete")
        complete_files = {
            name for item in artifacts if item.status == COMPLETE for name in item.output_files
        }
        if complete_files != set(reports):
            raise ValueError("cap/floor generated files differ from complete artifact statuses")
        represented = {item.analytic for item in artifacts if item.requested}
        if represented != set(requested):
            raise ValueError("cap/floor manifest does not cover every active analytic")
        if any(not name or Path(name).is_absolute() or ".." in Path(name).parts
               or not isinstance(content, str) for name, content in reports.items()):
            raise ValueError("cap/floor report names or content are invalid")
        object.__setattr__(self, "market_source_sha256",
                           MappingProxyType(dict(self.market_source_sha256)))
        object.__setattr__(self, "reports", MappingProxyType(reports))
        object.__setattr__(self, "artifacts", artifacts)
        object.__setattr__(self, "requested_analytics", requested)

    @property
    def requested_artifacts_complete(self) -> bool:
        return all(item.status == COMPLETE for item in self.artifacts if item.requested)


def _output_file(analytic, parameter: str, default: str) -> str:
    value = analytic.parameter(parameter, default) or default
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or path.name != value:
        raise ValueError(f"unsafe {analytic.name} output file {value!r}")
    return value


def _status(name: str, analytic: str, requested: bool, output_files=(), *,
            row_count: int | None = None, blockers=()) -> ExposureCapFloorArtifactStatus:
    if not requested:
        return ExposureCapFloorArtifactStatus(name, analytic, False, INACTIVE)
    if blockers:
        return ExposureCapFloorArtifactStatus(
            name, analytic, True, UNSUPPORTED, tuple(output_files), None, tuple(blockers),
        )
    if row_count is None:
        raise ValueError(f"complete artifact {name} needs a row count")
    return ExposureCapFloorArtifactStatus(
        name, analytic, True, COMPLETE, tuple(output_files), row_count,
    )


def build_exposure_capfloor_deterministic_reports(
    ore_xml: str | Path, *, assembly: ExposureMarketAssembly | None = None,
) -> ExposureCapFloorDeterministicReportBundle:
    """Build available ordinary reports and enumerate every requested analytic.

    The existing raw cap/floor valuation and additional-results adapter provide
    the sole pricing ledger. Curve/calibration capability is read from the
    already-resolved market; scenario and XVA output remain explicit blockers.
    """
    source = Path(ore_xml).resolve()
    case = read_raw_usd_capfloor_case(source)
    market = assembly or assemble_exposure_market(source, capfloor_case=case)
    if not isinstance(market, ExposureMarketAssembly) or market.entrypoint != source:
        raise ValueError("source-bound CapFloor market assembly is required")
    additional = build_exposure_capfloor_additional_results(source, assembly=market)
    config = parse_npv_report_config(source)
    request = read_ore_report_request(ET.parse(source).getroot())
    analytics = request.by_name
    active = request.active_by_name
    if not config.active or "npv" not in active:
        raise ValueError("the original CapFloor deterministic report requires active NPV")
    if config.base_currency is None:
        raise ValueError("the original CapFloor NPV base currency is required")

    reports: dict[str, str] = {}
    statuses: list[ExposureCapFloorArtifactStatus] = []
    npv_output = _output_file(analytics["npv"], "outputFileName", "npv.csv")
    report_role = market.roles["pricing"]
    npv_text = capfloor_npv_report(
        case, additional.pricing, config.base_currency, report_role,
    )
    reports[npv_output] = npv_text
    statuses.append(_status("npv", "npv", True, (npv_output,),
                            row_count=len(case.trades)))

    additional_requested = config.additional_results
    if additional_requested:
        text = render_configured_additional_results(config, additional.result_sets)
        reports[ADDITIONAL_RESULTS_FILENAME] = text
        statuses.append(_status(
            "additional_results", "npv", True, (ADDITIONAL_RESULTS_FILENAME,),
            row_count=max(0, len(text.splitlines()) - 1),
        ))
    else:
        statuses.append(_status("additional_results", "npv", False))

    cashflow = analytics.get("cashflow")
    if cashflow is not None and cashflow.active:
        flow_output = _output_file(cashflow, "outputFileName", "flows.csv")
        rows = capfloor_cashflow_rows(
            case, additional.pricing, config.base_currency, report_role,
        )
        reports[flow_output] = render_capfloor_cashflows(rows)
        statuses.append(_status("cashflow", "cashflow", True, (flow_output,),
                                row_count=len(rows)))
    else:
        statuses.append(_status("cashflow", "cashflow", False))

    coverage = None
    curves = analytics.get("curves")
    if curves is not None and curves.active:
        curve_output = _output_file(curves, "outputFileName", "curves.csv")
        try:
            coverage = inspect_original_curves_report(market)
            blockers = tuple(
                f"{column.role} {column.name} ({column.reference}): {column.blocker}"
                for column in coverage.blocked_columns
            )
            if blockers:
                statuses.append(_status("curves", "curves", True, (curve_output,),
                                        blockers=blockers))
                for filename, text in render_original_curve_diagnostics(coverage).items():
                    if filename in reports:
                        raise ValueError("curve diagnostic output collides with report")
                    reports[filename] = text
                    statuses.append(_status(filename.removesuffix(".csv"), "curves", True,
                                            (filename,), row_count=len(text.splitlines()) - 1))
            else:
                text = render_curves_csv(coverage.report_values)
                reports[curve_output] = text
                statuses.append(_status("curves", "curves", True, (curve_output,),
                                        row_count=len(coverage.grid)))
        except UnsupportedCurvesReport as exc:
            statuses.append(_status("curves", "curves", True, (curve_output,),
                                    blockers=(str(exc),)))
        calibration_requested = bool(coverage and
                                     coverage.request.output_todays_market_calibration)
        calibration_blocker = (coverage.market_calibration_blocker if coverage else
                               "selected curves request could not be inspected")
        calibration_files = (
            "todaysmarketcalibration.csv", "todaysmarketcalibration_cashflows.csv",
        )
        statuses.append(_status(
            "market_calibration", "curves", calibration_requested, calibration_files,
            blockers=((calibration_blocker,) if calibration_requested else ()),
        ))
    else:
        statuses.append(_status("curves", "curves", False))
        statuses.append(_status("market_calibration", "curves", False))

    simulation = analytics.get("simulation")
    if simulation is not None and simulation.active:
        files = tuple(_output_file(simulation, parameter, default)
                      for parameter, default in (
                          ("cubeFile", "cube.csv.gz"),
                          ("aggregationScenarioDataFileName", "scenariodata.csv.gz"),
                      ) if simulation.parameter(parameter) is not None)
        statuses.append(_status(
            "simulation", "simulation", True, files,
            blockers=(
                "the source multi-factor scenario generator is not implemented by this deterministic report route",
                "available CapFloor scenario marks require caller-supplied paths and cover only a bounded USD rate slice",
            ),
        ))
    else:
        statuses.append(_status("simulation", "simulation", False))

    xva = analytics.get("xva")
    if xva is not None and xva.active:
        files = tuple(_output_file(xva, parameter, "")
                      for parameter in ("rawCubeOutputFile", "netCubeOutputFile")
                      if xva.parameter(parameter))
        statuses.append(_status(
            "xva", "xva", True, files,
            blockers=(
                "source-consistent original CapFloor scenario cubes and XVA results are unavailable",
                "the requested exposure-profile and counterparty XVA reports are not generated",
            ),
        ))
    else:
        statuses.append(_status("xva", "xva", False))

    handled = {"npv", "cashflow", "curves", "simulation", "xva"}
    for analytic in request.analytics:
        if analytic.name in handled:
            continue
        if analytic.active:
            file_value = analytic.parameter("outputFileName")
            files = (() if file_value is None else
                     (_output_file(analytic, "outputFileName", ""),))
            statuses.append(_status(
                f"analytic:{analytic.name}", analytic.name, True, files,
                blockers=("no source-bound CapFloor report builder is available",),
            ))

    source_digest = sha256(source.read_bytes()).hexdigest()
    market_hashes = dict(additional.pricing.source_sha256)
    valuation_payload = repr((
        source_digest, tuple(sorted(market_hashes.items())),
        tuple((trade.trade_id, trade.usd_npv, trade.eur_npv)
              for trade in additional.pricing.trades),
        tuple((row.trade_id, row.period, row.signed_usd_pv)
              for trade in additional.pricing.trades for row in trade.rows),
    )).encode()
    digest = sha256(valuation_payload).hexdigest()
    return ExposureCapFloorDeterministicReportBundle(
        source_digest, market_hashes, digest, reports, tuple(statuses),
        tuple(active), coverage,
    )


__all__ = [
    "COMPLETE", "UNSUPPORTED", "INACTIVE", "ExposureCapFloorArtifactStatus",
    "ExposureCapFloorDeterministicReportBundle",
    "build_exposure_capfloor_deterministic_reports",
]
