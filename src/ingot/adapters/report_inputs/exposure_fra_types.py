"""Source-bound deterministic ORE reports for the original Exposure FRA case.

This adapter renders only the active NPV and cashflow reports from the
independently built raw-input pricing ledger.  It also returns explicit status
for every active analytic in ``ore_fra.xml``; incomplete curves, simulation,
and XVA requests are reported as unsupported instead of being hidden or
replaced with partial output.
"""
from __future__ import annotations

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from ingot.adapters.report_inputs.original_curves import OriginalCurvesReportCoverage
import csv
import io
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET
import QuantLib as ql
from ingot.adapters.scenario_inputs.exposure_fra_diagnostic import (
    ExposureFraCashflow,
    ExposureFraPricingDiagnostic,
    price_original_exposure_fra,
)
from ingot.reports.ore_csv_schema import FLOW_COLUMNS, NPV_COLUMNS, NA, _csv, _maturity_time
from ingot.adapters.report_inputs.original_curves import inspect_original_curves_report

COMPLETE = "COMPLETE"

UNSUPPORTED = "UNSUPPORTED"

INACTIVE = "INACTIVE"

class ExposureFraReportError(ValueError):
    """The original FRA report request cannot be rendered without assumptions."""

@dataclass(frozen=True)
class ExposureFraAnalyticStatus:
    analytic: str
    requested: bool
    status: str
    output_file: str | None
    row_count: int | None
    blockers: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.status not in {COMPLETE, UNSUPPORTED, INACTIVE}:
            raise ValueError("unknown FRA analytic status")
        if self.requested == (self.status == INACTIVE):
            raise ValueError("inactive and requested analytic status disagree")
        if self.status == COMPLETE and (self.output_file is None or self.row_count is None or self.blockers):
            raise ValueError("complete FRA report requires an output name and row count")
        if self.status == UNSUPPORTED and not self.blockers:
            raise ValueError("unsupported FRA analytic requires explicit blockers")

@dataclass(frozen=True)
class ExposureFraReportBundle:
    """Calculated in-memory reports and the status of the full raw XML request."""

    source_entrypoint_sha256: str
    market_source_sha256: Mapping[str, str]
    valuation_digest: str
    reports: Mapping[str, str]
    statuses: tuple[ExposureFraAnalyticStatus, ...]
    curve_coverage: OriginalCurvesReportCoverage | None = None

    def __post_init__(self) -> None:
        if any(not isinstance(value, str) or not value for value in (
                self.source_entrypoint_sha256, self.valuation_digest)):
            raise ValueError("FRA report provenance is required")
        if any(len(value) != 64 for value in self.market_source_sha256.values()):
            raise ValueError("FRA market provenance must contain SHA-256 digests")
        if len({status.analytic for status in self.statuses}) != len(self.statuses):
            raise ValueError("FRA analytic statuses must be unique")
        if len(set(self.reports)) != len(self.reports) or any(
                not name or Path(name).is_absolute() or ".." in Path(name).parts
                for name in self.reports):
            raise ValueError("FRA report output names must be safe relative paths")
        object.__setattr__(self, "market_source_sha256",
                           MappingProxyType(dict(self.market_source_sha256)))
        object.__setattr__(self, "reports", MappingProxyType(dict(self.reports)))

    @property
    def requested_analytics_complete(self) -> bool:
        return all(not item.requested or item.status == COMPLETE for item in self.statuses)
