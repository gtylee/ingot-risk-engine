"""Typed curve report values and ORE-compatible curves.csv rendering."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite

from ingot.reports.schema import csv_report, format_number


@dataclass(frozen=True, slots=True)
class CurveReportColumn:
    name: str
    values: tuple[float, ...] | None
    unavailable_reason: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("curve report column name is required")
        if self.values is None:
            if not self.unavailable_reason:
                raise ValueError("unavailable curve report columns need a reason")
            return
        values = tuple(float(value) for value in self.values)
        if self.unavailable_reason or any(not isfinite(value) or value <= 0 for value in values):
            raise ValueError("computed curve report columns need positive finite values")
        object.__setattr__(self, "values", values)


@dataclass(frozen=True, slots=True)
class CurveReportValues:
    grid: tuple[tuple[str, date], ...]
    columns: tuple[CurveReportColumn, ...]

    def __post_init__(self) -> None:
        grid, columns = tuple(self.grid), tuple(self.columns)
        if (not grid or not columns
                or any(not isinstance(column, CurveReportColumn) for column in columns)
                or any(not isinstance(label, str) or not label
                                           or not isinstance(day, date)
                                           for label, day in grid)
                or any(right[1] <= left[1] for left, right in zip(grid, grid[1:]))
                or len({column.name for column in columns}) != len(columns)
                or any(column.values is not None and len(column.values) != len(grid)
                       for column in columns)):
            raise ValueError("curve report values do not match a complete date grid")
        object.__setattr__(self, "grid", grid)
        object.__setattr__(self, "columns", columns)


def render_curves_csv(report: CurveReportValues) -> str:
    """Render all selected curve columns, refusing partial source coverage."""
    if not isinstance(report, CurveReportValues):
        raise TypeError("typed curve report values are required")
    blocked = tuple(column for column in report.columns if column.values is None)
    if blocked:
        first = blocked[0]
        raise ValueError(f"complete curves.csv unavailable; {first.name}: {first.unavailable_reason}")
    rows = [
        (tenor, sampled.isoformat(), *(format_number(column.values[index], 15)
                                      for column in report.columns))
        for index, (tenor, sampled) in enumerate(report.grid)
    ]
    return csv_report(("Tenor", "Date", *(column.name for column in report.columns)), rows)


def render_supported_curves_csv(report: CurveReportValues) -> str:
    """Render only computed columns in their selected native order.

    This is for an explicitly labelled diagnostic file, never a replacement
    for the original curves.csv if it contains any unsupported columns.
    """
    if not isinstance(report, CurveReportValues):
        raise TypeError("typed curve report values are required")
    columns = tuple(column for column in report.columns if column.values is not None)
    if not columns:
        raise ValueError("no computed curve report columns")
    return render_curves_csv(CurveReportValues(report.grid, columns))


@dataclass(frozen=True, slots=True)
class CurveReportCoverageRow:
    role: str
    name: str
    reference: str
    computed: bool
    blocker: str = ""
    sources: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        if (not self.role or not self.name or not self.reference
                or type(self.computed) is not bool
                or self.computed == bool(self.blocker)
                or self.computed != bool(self.sources)):
            raise ValueError("curve coverage row must explicitly attest computed source or blocker")


def render_curve_coverage_csv(rows: tuple[CurveReportCoverageRow, ...]) -> str:
    """Render diagnostic column status, source references and source hashes."""
    if not rows or any(not isinstance(row, CurveReportCoverageRow) for row in rows):
        raise ValueError("typed curve coverage rows required")
    return csv_report(("Role", "Column", "Reference", "Status", "Blocker", "SourcesSHA256"),
                      tuple((row.role, row.name, row.reference,
                             "COMPUTED" if row.computed else "UNSUPPORTED", row.blocker,
                             "|".join(f"{name}:{digest}" for name, digest in row.sources))
                            for row in rows))
