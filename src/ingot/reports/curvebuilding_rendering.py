"""Native-style CSV rendering for complete CurveBuilding curve coverage."""
from __future__ import annotations

from typing import TYPE_CHECKING

from ingot.reports.ore_curves_request import UnsupportedCurvesReport
from ingot.reports.schema import csv_report, format_number

if TYPE_CHECKING:
    from ingot.reports.curvebuilding_contracts import CurveBuildingCurvesCoverage


def render_curves_csv(coverage: CurveBuildingCurvesCoverage) -> str:
    """Render every selected curve, refusing to emit partial output."""
    if coverage.blocked_columns:
        first = coverage.blocked_columns[0]
        raise UnsupportedCurvesReport(
            "complete selected CurveBuilding curves.csv unavailable; first blocker: "
            f"{first.role} {first.name} ({first.reference}): {first.blocker}"
        )
    rows = [
        (
            tenor,
            sampled.isoformat(),
            *(
                format_number(column.values[row_index], 15)
                for column in coverage.columns
                if column.values is not None
            ),
        )
        for row_index, (tenor, sampled) in enumerate(coverage.grid)
    ]
    return csv_report(("Tenor", "Date", *(column.name for column in coverage.columns)), rows)
