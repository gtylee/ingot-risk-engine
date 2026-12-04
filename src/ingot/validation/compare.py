"""Strict CSV comparison helpers for external-oracle acceptance tests.

This module is deliberately not imported by the pricing/runtime path. It compares
two completed runs; it never reads reference outputs while INGOT is valuing.
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence


class ComparisonError(AssertionError):
    """Raised when schemas, row identities, multiplicities or values differ."""


@dataclass(frozen=True)
class CsvComparison:
    reference: str
    candidate: str
    row_count: int
    key_columns: tuple[str, ...]
    numeric_columns: tuple[str, ...]
    atol: float
    rtol: float
    column_tolerances: dict[str, tuple[float, float]]
    max_absolute_error: dict[str, float]


def _read(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ComparisonError(f"{path}: missing CSV header")
        if len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ComparisonError(f"{path}: duplicate column names")
        rows = list(reader)
        if any(None in row for row in rows):
            raise ComparisonError(f"{path}: row has more cells than header")
        if any(any(value is None for value in row.values()) for row in rows):
            raise ComparisonError(f"{path}: row has fewer cells than header")
        return list(reader.fieldnames), rows


def compare_csv(reference: str | Path, candidate: str | Path, *,
                key_columns: Sequence[str], numeric_columns: Sequence[str],
                atol: float = 1e-8, rtol: float = 1e-10,
                tolerances: Mapping[str, tuple[float, float]] | None = None) -> CsvComparison:
    """Compare full schemas, key multiplicity, and numeric values.

    Rows sharing a key retain their multiplicity, not collapsed into a dict;
    exact fields are matched and numeric values are checked for each row.
    Non-numeric columns must match exactly. Numeric comparisons use
    ``abs(a-b) <= atol + rtol * abs(reference)``. No columns are silently
    discarded and NaN/Infinity are rejected.
    """
    ref_path, got_path = Path(reference), Path(candidate)
    ref_header, ref_rows = _read(ref_path)
    got_header, got_rows = _read(got_path)
    if ref_header != got_header:
        raise ComparisonError(f"schema mismatch: reference={ref_header!r}; candidate={got_header!r}")
    keys, nums = tuple(key_columns), tuple(numeric_columns)
    per_column = {col: tuple((tolerances or {}).get(col, (atol, rtol))) for col in nums}
    if any(a < 0 or r < 0 for a, r in per_column.values()):
        raise ValueError("numeric tolerances must be non-negative")
    if not keys or set(keys) & set(nums):
        raise ValueError("provide at least one key column; keys and numeric columns must be disjoint")
    missing = (set(keys) | set(nums)) - set(ref_header)
    if missing:
        raise ValueError(f"comparison columns absent from CSV: {sorted(missing)}")
    # Every remaining field is part of the exact contract.
    exact_cols = [c for c in ref_header if c not in nums]
    def group(rows: list[dict[str, str]], label: str):
        out: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
        for row in rows:
            key = tuple(row[c] for c in keys)
            if any(v == "" for v in key):
                raise ComparisonError(f"{label}: empty row key {key!r}")
            out[key].append(row)
        return out
    rg, cg = group(ref_rows, "reference"), group(got_rows, "candidate")
    duplicate_ref = [key for key, rows in rg.items() if len(rows) != 1]
    duplicate_got = [key for key, rows in cg.items() if len(rows) != 1]
    if duplicate_ref or duplicate_got:
        raise ComparisonError(f"duplicate row key/multiplicity mismatch: reference={duplicate_ref[:5]!r}; candidate={duplicate_got[:5]!r}")
    if set(rg) != set(cg):
        raise ComparisonError(f"row-key mismatch: missing={sorted(set(rg)-set(cg))[:5]!r}; "
                              f"extra={sorted(set(cg)-set(rg))[:5]!r}")
    errors = {c: 0.0 for c in nums}
    numeric_failures: list[str] = []
    for key in sorted(rg):
        left, right = rg[key], cg[key]
        if len(left) != len(right):
            raise ComparisonError(f"row multiplicity mismatch for {key!r}: {len(left)} != {len(right)}")
        # Stable pair duplicates by exact, non-numeric attributes, preserving multiplicity.
        left.sort(key=lambda r: tuple(r[c] for c in exact_cols))
        right.sort(key=lambda r: tuple(r[c] for c in exact_cols))
        for i, (a, b) in enumerate(zip(left, right)):
            diffs = [c for c in exact_cols if a[c] != b[c]]
            if diffs:
                raise ComparisonError(f"exact field mismatch at {key!r} duplicate {i}: "
                                      + ", ".join(f"{c}={a[c]!r}!={b[c]!r}" for c in diffs[:5]))
            for col in nums:
                try:
                    x, y = float(a[col]), float(b[col])
                except ValueError as e:
                    # ORE uses explicit markers such as #N/A for undefined
                    # fixing/option fields. They remain exact textual contract.
                    if a[col] == b[col]:
                        continue
                    raise ComparisonError(f"non-numeric {col} differs at {key!r}: {a[col]!r}, {b[col]!r}") from e
                if not (math.isfinite(x) and math.isfinite(y)):
                    raise ComparisonError(f"non-finite {col} at {key!r}")
                error = abs(x-y)
                errors[col] = max(errors[col], error)
                col_atol, col_rtol = per_column[col]
                if error > col_atol + col_rtol * abs(x):
                    numeric_failures.append(
                        f"{col} mismatch at {key!r}: {x:.17g} vs {y:.17g}; "
                        f"abs_error={error:.6g}, tolerance={col_atol + col_rtol*abs(x):.6g}"
                    )
    if numeric_failures:
        raise ComparisonError("numeric comparison failed:\n" + "\n".join(numeric_failures))
    return CsvComparison(str(ref_path), str(got_path), len(ref_rows), keys, nums,
                         atol, rtol, per_column, errors)
