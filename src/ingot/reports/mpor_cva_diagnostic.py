"""Explicitly limited CSV report for source-bound MPOR CVA diagnostics."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from .schema import csv_report, currency, day, format_number, name, number


@dataclass(frozen=True, slots=True)
class MporCvaDiagnosticRow:
    netting_set_id: str
    asof: date
    currency: str
    run_id: str
    measure: str
    model_clock: str
    stream_algorithm: str
    stream_seed: int
    cva: float
    path_count: int
    default_events: int
    mpor_calendar_days: int
    factor_order: tuple[str, ...]
    unsupported_factor_families: tuple[str, ...]
    source_provenance_sha256: str
    scope: str
    native_comparison: str


def render_mpor_cva_diagnostic(row: MporCvaDiagnosticRow) -> str:
    """Render computed CVA and its model/source scope without ORE XVA fields."""
    if not isinstance(row, MporCvaDiagnosticRow):
        raise TypeError("typed MPOR CVA diagnostic row is required")
    netting = name(row.netting_set_id, "netting set")
    asof = day(row.asof)
    code = currency(row.currency)
    run_id = name(row.run_id, "scenario run ID")
    measure = name(row.measure, "simulation measure")
    model_clock = name(row.model_clock, "model clock")
    stream_algorithm = name(row.stream_algorithm, "random stream algorithm")
    if type(row.stream_seed) is not int or row.stream_seed < 0:
        raise ValueError("MPOR diagnostic stream seed must be a non-negative integer")
    cva = number(row.cva, "CVA", nonnegative=True)
    if (type(row.path_count) is not int or row.path_count < 1
            or type(row.default_events) is not int or row.default_events < 1
            or type(row.mpor_calendar_days) is not int or row.mpor_calendar_days < 0):
        raise ValueError("MPOR diagnostic path and event counts must be positive integers")
    factors = tuple(row.factor_order)
    unsupported = tuple(row.unsupported_factor_families)
    if (not factors or len(set(factors)) != len(factors)
            or any(not isinstance(value, str) or not value for value in factors + unsupported)):
        raise ValueError("MPOR diagnostic factor scope is invalid")
    if len(row.source_provenance_sha256) != 64 or any(
            value not in "0123456789abcdef" for value in row.source_provenance_sha256):
        raise ValueError("MPOR diagnostic requires a lowercase SHA-256 provenance digest")
    scope = name(row.scope, "diagnostic scope")
    comparison = name(row.native_comparison, "native comparison status")
    columns = (
        "NettingSetId", "AsOf", "Currency", "RunId", "Measure", "ModelClock",
        "StreamAlgorithm", "StreamSeed", "CVA", "PathCount", "DefaultEvents",
        "MporCalendarDays", "FactorOrder", "UnsupportedFactorFamilies",
        "SourceProvenanceSHA256", "Scope", "NativeComparison",
    )
    values = (
        netting, asof.isoformat(), code, run_id, measure, model_clock,
        stream_algorithm, str(row.stream_seed), format_number(cva, 2),
        str(row.path_count), str(row.default_events), str(row.mpor_calendar_days),
        ";".join(factors),
        ";".join(unsupported) if unsupported else "none",
        row.source_provenance_sha256, scope, comparison,
    )
    return csv_report(columns, [values])


__all__ = ["MporCvaDiagnosticRow", "render_mpor_cva_diagnostic"]
