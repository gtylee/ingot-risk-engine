"""Typed MarketRisk sensitivity result plus explicit scope coverage."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from ingot.reports.ore_sensitivity import OreSensitivityReport, render_typed_ore_sensitivity_report
from ingot.reports.schema import csv_report, name


@dataclass(frozen=True, slots=True)
class MarketRiskSensitivityCoverageRow:
    category: str
    identifier: str
    status: str
    detail: str

    def __post_init__(self) -> None:
        for field in ("category", "status"):
            object.__setattr__(self, field, name(getattr(self, field), f"coverage {field}"))
        for field in ("identifier", "detail"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip() or "\n" in value or "\r" in value:
                raise ValueError(f"coverage {field} must be non-empty single-line text")
            object.__setattr__(self, field, value.strip())


@dataclass(frozen=True, slots=True)
class MarketRiskSensitivityReport:
    sensitivity: OreSensitivityReport
    coverage: tuple[MarketRiskSensitivityCoverageRow, ...]
    sensitivity_file: str
    coverage_file: str

    def __post_init__(self) -> None:
        rows = tuple(self.coverage)
        if (not isinstance(self.sensitivity, OreSensitivityReport) or not rows
                or any(not isinstance(row, MarketRiskSensitivityCoverageRow) for row in rows)):
            raise ValueError("MarketRisk report requires typed sensitivity and coverage rows")
        for field in ("sensitivity_file", "coverage_file"):
            value = getattr(self, field)
            path = Path(value) if isinstance(value, str) else None
            if (path is None or not value or path.is_absolute() or ".." in path.parts
                    or path.suffix.casefold() != ".csv"):
                raise ValueError(f"MarketRisk {field} must be a safe CSV output path")
            object.__setattr__(self, field, path.as_posix())
        if self.sensitivity_file == self.coverage_file:
            raise ValueError("MarketRisk sensitivity and coverage outputs must be distinct")
        object.__setattr__(self, "coverage", rows)


@dataclass(frozen=True, slots=True)
class MarketRiskSensitivityArtifacts:
    sensitivity_file: str
    sensitivity_csv: str
    coverage_file: str
    coverage_csv: str

    @property
    def files(self) -> Mapping[str, str]:
        return MappingProxyType({
            self.sensitivity_file: self.sensitivity_csv,
            self.coverage_file: self.coverage_csv,
        })


_COVERAGE_COLUMNS = ("Category", "Identifier", "Status", "Detail")


def render_market_risk_sensitivity_report(
    report: MarketRiskSensitivityReport,
) -> MarketRiskSensitivityArtifacts:
    """Serialize supported ORE rows and a separate explicit scope ledger."""
    if not isinstance(report, MarketRiskSensitivityReport):
        raise TypeError("typed MarketRisk sensitivity report is required")
    coverage = tuple((row.category, row.identifier, row.status, row.detail)
                     for row in report.coverage)
    return MarketRiskSensitivityArtifacts(
        report.sensitivity_file,
        render_typed_ore_sensitivity_report(report.sensitivity),
        report.coverage_file,
        csv_report(_COVERAGE_COLUMNS, list(coverage)),
    )


__all__ = ["MarketRiskSensitivityArtifacts", "MarketRiskSensitivityCoverageRow",
           "MarketRiskSensitivityReport", "render_market_risk_sensitivity_report"]
