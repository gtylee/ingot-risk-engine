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
    artifact_sha256: str
    configuration_sha256: str
    generated_horizon_end: date
    last_supported_valuation_date: date
    omitted_terminal_events: tuple[tuple[date, date], ...]
    unsupported_analytics: tuple[str, ...]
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
    for label, value in (("artifact", row.artifact_sha256),
                         ("configuration", row.configuration_sha256)):
        if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
            raise ValueError(f"MPOR diagnostic requires a lowercase SHA-256 {label} digest")
    if (type(row.generated_horizon_end) is not date
            or type(row.last_supported_valuation_date) is not date
            or row.last_supported_valuation_date > row.generated_horizon_end):
        raise ValueError("MPOR diagnostic horizon coverage dates are invalid")
    omitted = tuple(row.omitted_terminal_events)
    if any(type(default) is not date or type(closeout) is not date
           or default >= closeout or closeout <= row.generated_horizon_end
           for default, closeout in omitted):
        raise ValueError("MPOR diagnostic omitted terminal events must exceed the generated horizon")
    analytics = tuple(row.unsupported_analytics)
    if (not analytics or len(set(analytics)) != len(analytics)
            or any(not isinstance(value, str) or not value for value in analytics)):
        raise ValueError("MPOR diagnostic unsupported analytics must be explicit")
    scope = name(row.scope, "diagnostic scope")
    comparison = name(row.native_comparison, "native comparison status")
    columns = (
        "NettingSetId", "AsOf", "Currency", "RunId", "Measure", "ModelClock",
        "StreamAlgorithm", "StreamSeed", "CVA", "PathCount", "DefaultEvents",
        "MporCalendarDays", "FactorOrder", "UnsupportedFactorFamilies",
        "ArtifactSHA256", "ConfigurationSHA256", "GeneratedHorizonEnd",
        "LastSupportedValuationDate", "OmittedTerminalEvents", "UnsupportedAnalytics",
        "SourceProvenanceSHA256", "Scope", "NativeComparison",
    )
    values = (
        netting, asof.isoformat(), code, run_id, measure, model_clock,
        stream_algorithm, str(row.stream_seed), format_number(cva, 2),
        str(row.path_count), str(row.default_events), str(row.mpor_calendar_days),
        ";".join(factors),
        ";".join(unsupported) if unsupported else "none",
        row.artifact_sha256, row.configuration_sha256,
        row.generated_horizon_end.isoformat(), row.last_supported_valuation_date.isoformat(),
        ";".join(f"{default.isoformat()}:{closeout.isoformat()}"
                  for default, closeout in omitted) if omitted else "none",
        ";".join(analytics),
        row.source_provenance_sha256, scope, comparison,
    )
    return csv_report(columns, [values])


__all__ = ["MporCvaDiagnosticRow", "render_mpor_cva_diagnostic"]
