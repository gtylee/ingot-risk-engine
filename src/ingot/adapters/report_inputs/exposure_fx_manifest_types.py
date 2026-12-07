"""Typed status and result contracts for the raw Exposure FX report manifest."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from ingot.adapters.report_inputs.original_curves import OriginalCurvesReportCoverage
from ingot.reports.additional_result_schema import AdditionalTradeResults
from ingot.reports.additional_result_values import AdditionalCashflowResult
from ingot.reports.ore_npv import OreNpvReportRow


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
        complete_files = tuple(
            name for item in artifacts if item.status == COMPLETE for name in item.output_files
        )
        requested_files = tuple(
            name for item in artifacts if item.requested for name in item.output_files
        )
        if (len(complete_files) != len(set(complete_files))
                or len(requested_files) != len(set(requested_files))
                or set(complete_files) != set(reports)):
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
