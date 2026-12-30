"""Artifact manifest for deterministic reports from the original Exposure FRA request."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

from ingot.adapters.report_inputs.original_curves import render_original_curve_diagnostics
from ingot.adapters.report_inputs.exposure_fra_reports import render_original_exposure_fra_reports
from ingot.adapters.report_inputs.exposure_fra_types import (
    COMPLETE, INACTIVE, UNSUPPORTED, ExposureFraReportBundle, ExposureFraReportError,
)
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.reports.additional_result_serialization import ADDITIONAL_RESULTS_FILENAME
from ingot.reports.ore_request import OreReportRequestError, parse_ore_boolean


@dataclass(frozen=True, slots=True)
class ExposureFraArtifactStatus:
    """Requested output files and their computed or blocked state."""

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
                or any(not _safe_relative_file(name) for name in files)):
            raise ValueError("FRA artifact status has invalid identity or output files")
        if self.status == COMPLETE:
            if (not self.requested or len(files) != 1
                    or isinstance(self.row_count, bool)
                    or not isinstance(self.row_count, int) or self.row_count < 0 or blockers):
                raise ValueError("complete FRA artifact needs one output and a row count")
        elif self.status == UNSUPPORTED:
            if not self.requested or self.row_count is not None or not blockers:
                raise ValueError("unsupported FRA artifact needs a request and blockers")
        elif self.requested or files or self.row_count is not None or blockers:
            raise ValueError("inactive FRA artifact cannot claim requested output")
        object.__setattr__(self, "output_files", files)
        object.__setattr__(self, "blockers", blockers)


@dataclass(frozen=True, slots=True)
class ExposureFraDeterministicArtifactManifest:
    """Source-bound FRA report files and status for each requested artifact."""

    source_entrypoint_sha256: str
    market_source_sha256: Mapping[str, str]
    valuation_digest: str
    reports: Mapping[str, str]
    artifacts: tuple[ExposureFraArtifactStatus, ...]
    requested_analytics: tuple[str, ...]
    scope: str = "original Exposure FRA ordinary deterministic reports; no simulation/XVA parity"

    def __post_init__(self) -> None:
        reports = dict(self.reports)
        artifacts = tuple(self.artifacts)
        requested = tuple(self.requested_analytics)
        if (len(self.source_entrypoint_sha256) != 64 or len(self.valuation_digest) != 64
                or any(len(digest) != 64 for digest in self.market_source_sha256.values())
                or len({item.name for item in artifacts}) != len(artifacts)
                or len(set(requested)) != len(requested) or not self.scope):
            raise ValueError("FRA deterministic manifest provenance or artifact identities are invalid")
        complete_files = {
            name for item in artifacts if item.status == COMPLETE for name in item.output_files
        }
        if complete_files != set(reports):
            raise ValueError("FRA generated files differ from complete artifact statuses")
        represented = {item.analytic for item in artifacts if item.requested}
        if represented != set(requested):
            raise ValueError("FRA manifest does not cover every active analytic")
        if any(not _safe_relative_file(name) or not isinstance(content, str)
               for name, content in reports.items()):
            raise ValueError("FRA report names or contents are invalid")
        object.__setattr__(self, "market_source_sha256",
                           MappingProxyType(dict(self.market_source_sha256)))
        object.__setattr__(self, "reports", MappingProxyType(reports))
        object.__setattr__(self, "artifacts", artifacts)
        object.__setattr__(self, "requested_analytics", requested)

    @property
    def requested_artifacts_complete(self) -> bool:
        return all(item.status == COMPLETE for item in self.artifacts if item.requested)


def _safe_relative_file(value: str) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    path = Path(value)
    return not path.is_absolute() and ".." not in path.parts


def _configured_files(analytic_name: str, request) -> tuple[str, ...]:
    if analytic_name == "simulation":
        parameters = ("cubeFile", "aggregationScenarioDataFileName")
    elif analytic_name == "xva":
        parameters = ("rawCubeOutputFile", "netCubeOutputFile")
    else:
        parameters = ()
    values = tuple(request.parameter(name) for name in parameters)
    return tuple(value for value in values if value)


def build_original_exposure_fra_deterministic_manifest(
    ore_xml: str | Path,
    *,
    report_bundle: ExposureFraReportBundle | None = None,
) -> ExposureFraDeterministicArtifactManifest:
    """Expose the existing FRA report calculation as a complete request manifest.

    The wrapped report bundle is the sole pricing and serialization path. Pass
    it in when already available to avoid repeating any valuation work.
    """
    source = Path(ore_xml).resolve()
    try:
        raw = source.read_bytes()
        root = ET.fromstring(raw)
        request = read_ore_report_request(root)
    except (OSError, ET.ParseError, OreReportRequestError) as exc:
        raise ExposureFraReportError("cannot read original FRA artifact request") from exc
    try:
        active = request.active_by_name
        # Native oreapp.cpp sets optional flags only for nonempty tokens.
        # inputparameters.hpp defaults: NPV additional=false; calibration and
        # XVA exposure profiles/CVA=true.
        flags = {
            (name, parameter): parse_ore_boolean(
                active[name].parameter(parameter) or default, f"{name}/{parameter}")
            for name, parameter, default in (
                ("npv", "additionalResults", "N"),
                ("curves", "outputTodaysMarketCalibration", "Y"),
                ("xva", "exposureProfiles", "Y"),
                ("xva", "exposureProfilesByTrade", "Y"),
                ("xva", "cva", "Y"),
            ) if name in active
        }
    except OreReportRequestError as exc:
        raise ExposureFraReportError(str(exc)) from exc
    bundle = report_bundle or render_original_exposure_fra_reports(source)
    if not isinstance(bundle, ExposureFraReportBundle):
        raise ExposureFraReportError("FRA artifact manifest requires a typed report bundle")
    if bundle.source_entrypoint_sha256 != sha256(raw).hexdigest():
        raise ExposureFraReportError("FRA report bundle belongs to a different source entrypoint")

    status_by_name = {item.analytic: item for item in bundle.statuses}
    if set(status_by_name) != set(request.by_name):
        raise ExposureFraReportError("FRA report bundle does not cover the source analytic request")

    artifacts: list[ExposureFraArtifactStatus] = []
    reports = dict(bundle.reports)
    for analytic_name, report_status in status_by_name.items():
        analytic = request.by_name[analytic_name]
        if report_status.requested != analytic.active:
            raise ExposureFraReportError("FRA report status differs from the source active flag")
        if not report_status.requested:
            artifacts.append(ExposureFraArtifactStatus(
                analytic_name, analytic_name, False, INACTIVE,
            ))
            continue

        files: list[str] = []
        if report_status.output_file:
            files.append(report_status.output_file)
        files.extend(_configured_files(analytic_name, analytic))
        if len(set(files)) != len(files) or any(not _safe_relative_file(name) for name in files):
            raise ExposureFraReportError(f"{analytic_name} request has unsafe or duplicate output files")

        blockers = tuple(report_status.blockers)
        if analytic_name == "curves":
            calibration_requested = flags[("curves", "outputTodaysMarketCalibration")]
            calibration_blockers = tuple(
                item for item in blockers if "calibration" in item.lower()
            )
            blockers = tuple(item for item in blockers if item not in calibration_blockers)
            if bundle.curve_coverage is not None:
                for filename, text in render_original_curve_diagnostics(bundle.curve_coverage).items():
                    if filename in reports:
                        raise ExposureFraReportError("curve diagnostic output collides with report")
                    reports[filename] = text
                    artifacts.append(ExposureFraArtifactStatus(
                        filename.removesuffix(".csv"), "curves", True, COMPLETE, (filename,),
                        len(text.splitlines()) - 1))
            if calibration_requested:
                if not calibration_blockers:
                    blocker = (bundle.curve_coverage.market_calibration_blocker
                               if bundle.curve_coverage is not None else "")
                    calibration_blockers = (blocker or
                        "requested today's-market calibration companion is unavailable",)
                artifacts.append(ExposureFraArtifactStatus(
                    "market_calibration", "curves", True, UNSUPPORTED,
                    ("todaysmarketcalibration.csv", "todaysmarketcalibration_cashflows.csv"),
                    None, calibration_blockers,
                ))
            else:
                artifacts.append(ExposureFraArtifactStatus(
                    "market_calibration", "curves", False, INACTIVE,
                ))

        artifacts.append(ExposureFraArtifactStatus(
            analytic_name, analytic_name, True, report_status.status,
            tuple(files), report_status.row_count, blockers,
        ))

        if analytic_name == "xva":
            for parameter, artifact_name in (
                ("exposureProfiles", "xva_exposure_profiles"),
                ("exposureProfilesByTrade", "xva_exposure_profiles_by_trade"),
                ("cva", "xva_cva"),
            ):
                if flags[("xva", parameter)]:
                    artifacts.append(ExposureFraArtifactStatus(
                        artifact_name, "xva", True, UNSUPPORTED, (), None,
                        (f"the source requests {parameter}=Y, but this FRA report route does not generate that artifact",),
                    ))
                else:
                    artifacts.append(ExposureFraArtifactStatus(
                        artifact_name, "xva", False, INACTIVE,
                    ))

        if analytic_name == "npv":
            additional_requested = flags[("npv", "additionalResults")]
            if additional_requested:
                artifacts.append(ExposureFraArtifactStatus(
                    "additional_results", "npv", True, UNSUPPORTED,
                    (ADDITIONAL_RESULTS_FILENAME,), None,
                    ("the existing FRA report route does not populate requested NPV additional results",),
                ))
            else:
                artifacts.append(ExposureFraArtifactStatus(
                    "additional_results", "npv", False, INACTIVE,
                ))

    return ExposureFraDeterministicArtifactManifest(
        bundle.source_entrypoint_sha256, bundle.market_source_sha256,
        bundle.valuation_digest, reports, tuple(artifacts), tuple(active),
    )


def build_fra_cli_bundle(source: Path, bundle_factory):
    """Use the existing deterministic FRA manifest to own CLI assembly."""
    report_bundle = render_original_exposure_fra_reports(source)
    manifest = build_original_exposure_fra_deterministic_manifest(
        source, report_bundle=report_bundle)
    return bundle_factory("exposure_fra_deterministic", source,
                          manifest.requested_analytics, manifest.reports,
                          manifest.requested_artifacts_complete, manifest.scope,
                          manifest.artifacts)


__all__ = [
    "ExposureFraArtifactStatus", "ExposureFraDeterministicArtifactManifest",
    "build_original_exposure_fra_deterministic_manifest",
]
