"""ORE-compatible serialization for pathwise CVA credit bucket sensitivities."""
from __future__ import annotations

from ingot.exposure.cva_sensitivity import CvaSpreadSensitivity
from ingot.reports.schema import csv_report, format_number, name


_COLUMNS = (
    "NettingSet", "Time", "CvaHazardRateSensitivity", "CvaSpreadSensitivity",
)


def render_cva_spread_sensitivity(
    netting_set: str, sensitivity: CvaSpreadSensitivity,
) -> str:
    """Render the native ``cva_sensitivity_nettingset`` report schema."""
    net = name(netting_set, "CVA sensitivity netting set")
    if not isinstance(sensitivity, CvaSpreadSensitivity) or not sensitivity.buckets:
        raise TypeError("typed non-empty CVA credit sensitivity is required")
    rows = [(
        net,
        format_number(bucket.time, precision=6),
        format_number(bucket.cva_hazard_delta, precision=6),
        format_number(bucket.cva_per_spread, precision=6),
    ) for bucket in sensitivity.buckets]
    return csv_report(_COLUMNS, rows)


__all__ = ["render_cva_spread_sensitivity"]
