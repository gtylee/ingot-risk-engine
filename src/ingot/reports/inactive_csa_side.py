"""Native-format side reports for explicitly inactive valuation analytics."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from ingot.conventions.daycounts import year_fraction
from ingot.reports.schema import csv_report, name


@dataclass(frozen=True, slots=True)
class InactiveCsaSideReportInputs:
    """Source adapter must explicitly establish every excluded calculation."""

    dates: tuple[date, ...]  # as-of followed by future source cube dates
    netting_csa_active: Mapping[str, bool]
    cva_sensitivity_active: bool
    colva_active: bool
    collateral_floor_active: bool

    def __post_init__(self):
        csa = dict(self.netting_csa_active)
        if (not csa or any(name(key, "netting set") != key
                           or Path(key).name != key or key in {".", ".."}
                           or value is not False for key,value in csa.items())
                or self.cva_sensitivity_active is not False
                or self.colva_active is not False
                or self.collateral_floor_active is not False):
            raise ValueError("inactive side reports require explicitly inactive CSA and analytics")
        dates = tuple(self.dates)
        if (len(dates) < 2 or any(type(day) is not date for day in dates)
                or any(a >= b for a,b in zip(dates, dates[1:]))):
            raise ValueError("side report dates must be as-of and ordered future source dates")
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "netting_csa_active", MappingProxyType(csa))


def render_inactive_csa_side_reports(inputs: InactiveCsaSideReportInputs) -> Mapping[str, str]:
    """Render verified inactive COLVA/floor and empty CVA-sensitivity reports.

    The native exposure postprocessor writes these individual files even when
    flags are off. No sensitivity values exist in that state. Inactive CSA
    has zero future collateral balances and adjustments; the COLVA summary
    row has null date/time/increments, and the source grid starts after as-of.
    """
    if not isinstance(inputs, InactiveCsaSideReportInputs):
        raise TypeError("explicitly inactive source report inputs are required")
    asof, *future = inputs.dates
    result = {}
    for netting in sorted(inputs.netting_csa_active):
        result[f"cva_sensitivity_nettingset_{netting}.csv"] = csv_report(
            ("NettingSet", "Time", "CvaHazardRateSensitivity", "CvaSpreadSensitivity"), [])
        result[f"colva_nettingset_{netting}.csv"] = render_inactive_colva_report(
            netting, inputs.dates)
    return MappingProxyType(result)


def render_inactive_colva_report(netting: str, dates: tuple[date, ...]) -> str:
    """Render the zero-collateral COLVA schema when the CSA is inactive."""
    asof, *future = tuple(dates)
    rows = [(netting, "#N/A", "#N/A", "#N/A", "#N/A", "0.0000", "#N/A", "0.0000")]
    rows.extend((netting, day.isoformat(),
                 f"{year_fraction('ACT/ACT', asof, day):.4f}",
                 "0.0000", "0.0000", "0.0000", "0.0000", "0.0000")
                for day in future)
    return csv_report(("NettingSet", "Date", "Time", "CollateralBalance", "COLVA Increment",
                       "COLVA", "CollateralFloor Increment", "CollateralFloor"), rows)
