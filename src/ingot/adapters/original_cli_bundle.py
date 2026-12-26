"""Validated report bundle records shared by bounded original-CLI adapters."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from ingot.adapters.original_cli_completion import _artifact_row, core_analytics_complete
from ingot.adapters.original_cli_publisher import MANIFEST_FILENAME
from ingot.reports.chunks import ReportChunks, ReportContent
from ingot.reports.publication import report_filename


@dataclass(frozen=True, slots=True)
class OriginalCliReportBundle:
    capability: str
    entrypoint: Path
    source_sha256: str
    requested_analytics: tuple[str, ...]
    reports: Mapping[str, ReportContent]
    complete: bool
    scope: str
    artifacts: tuple[Mapping[str, object], ...] = ()
    error: str | None = None

    def __post_init__(self) -> None:
        reports = dict(self.reports)
        canonical_names = tuple(name.casefold() for name in reports if isinstance(name, str))
        if (not self.capability or not self.scope or len(self.source_sha256) != 64
                or not self.entrypoint.is_absolute()
                or len(set(self.requested_analytics)) != len(self.requested_analytics)
                or len(canonical_names) != len(set(canonical_names))
                or any(not report_filename(name)
                       or name.casefold() == MANIFEST_FILENAME.casefold()
                       or not isinstance(text, (str, bytes, ReportChunks)) for name, text in reports.items())
                or type(self.complete) is not bool):
            raise ValueError("original CLI report bundle has invalid identity or outputs")
        object.__setattr__(self, "reports", MappingProxyType(reports))
        object.__setattr__(self, "requested_analytics", tuple(self.requested_analytics))
        object.__setattr__(self, "artifacts", tuple(MappingProxyType(dict(row))
                                                     for row in self.artifacts))

    @property
    def generation_metadata(self) -> Mapping[str, object]:
        return {
            "capability": self.capability,
            "scope": self.scope,
            "source_entrypoint": str(self.entrypoint),
            "source_entrypoint_sha256": self.source_sha256,
            "requested_analytics": self.requested_analytics,
            "complete": self.complete,
            "core_analytics_complete": self.core_analytics_complete,
            "error": self.error,
            "artifacts": [dict(row) for row in self.artifacts],
        }

    @property
    def publication_names(self) -> tuple[str, ...]:
        return (*self.reports, MANIFEST_FILENAME)

    @property
    def core_analytics_complete(self) -> bool:
        return core_analytics_complete(self.requested_analytics, self.artifacts)

    @property
    def diagnostic(self) -> str:
        if self.error:
            return self.error
        return "" if self.complete else (
            "one or more requested analytics are unsupported or partial; see "
            f"{MANIFEST_FILENAME}")


def _bundle(capability: str, source: Path, requested: tuple[str, ...], reports,
            complete: bool, scope: str, artifacts=()) -> OriginalCliReportBundle:
    return OriginalCliReportBundle(
        capability, source, sha256(source.read_bytes()).hexdigest(), requested, dict(reports),
        bool(complete), scope, tuple(_artifact_row(item) for item in artifacts),
    )
