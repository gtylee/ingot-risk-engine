"""Strict CSV primitives for computed ORE-format report rows."""
from __future__ import annotations

import csv
from datetime import date, datetime
from io import StringIO
from math import copysign, isfinite


NA = "#N/A"


def currency(value: str) -> str:
    if not isinstance(value, str) or len(value) != 3 or not value.isascii() or not value.isalpha():
        raise ValueError("report currency must be a three-letter code")
    return value.upper()


def name(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or "," in value or "\n" in value:
        raise ValueError(f"{label} must be a non-empty report identifier")
    return value.strip()


def day(value: date) -> date:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise ValueError("report date must be a calendar date")
    return value


def number(value: float, label: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{label} must be finite and computed")
    result = float(value)
    if result == 0:
        result = 0.0
    if nonnegative and result < 0:
        raise ValueError(f"{label} must be nonnegative")
    return result


def format_number(value: float | None, precision: int | None = None) -> str:
    if value is None:
        return NA
    number(value, "report number")
    return format(value, f".{precision}f") if precision is not None else format(value, ".15g")


def native_fixed_four(value: float) -> str:
    # Native fixed CSV uses QuantLib Closest, with half units away from zero. Exact
    # half-unit ties at the report scale are not Python round-to-even.
    value = float(value)
    if value == 0.0:
        return "-0.0000" if copysign(1.0, value) < 0 else "0.0000"
    scaled = abs(value) * 10_000
    whole = int(scaled)
    if scaled - whole == .5:
        integer, fraction = divmod(whole + 1, 10_000)
        return f"{'-' if value < 0 else ''}{integer}.{fraction:04d}"
    return f"{value:.4f}"


def csv_report(columns: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    stream = StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("#" + columns[0], *columns[1:]))
    for row in rows:
        if len(row) != len(columns):
            raise ValueError("report row does not match schema")
        writer.writerow(row)
    return stream.getvalue()
