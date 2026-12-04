"""ORE-format curve report contract for already computed discount factors."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Mapping, Sequence

from ingot.reports.schema import csv_report, day, format_number, name, number


@dataclass(frozen=True, slots=True)
class CurveRow:
    tenor: str
    date: date
    discounts: Mapping[str, float]


def render_curves(asof: date, curve_names: Sequence[str], rows: Sequence[CurveRow]) -> str:
    """Serialize ordered curve grid rows; no curve calibration is performed."""
    day(asof)
    columns = tuple(name(item, "curve name") for item in curve_names)
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("curve names must be non-empty and unique")
    if not rows:
        raise ValueError("curve report needs computed rows")
    output: list[tuple[str, ...]] = []
    previous = asof
    for row in rows:
        if not isinstance(row, CurveRow) or day(row.date) <= previous:
            raise ValueError("curve dates must increase after asof")
        previous = row.date
        if set(row.discounts) != set(columns):
            raise ValueError("curve row must contain exactly the named curves")
        tenor = name(row.tenor, "curve tenor")
        values = tuple(format_number(number(row.discounts[key], key)) for key in columns)
        if any(row.discounts[key] <= 0 for key in columns):
            raise ValueError("discount factors must be positive")
        output.append((tenor, row.date.isoformat(), *values))
    return csv_report(("Tenor", "Date", *columns), output)
