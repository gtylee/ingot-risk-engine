"""Private in-memory staging for source-built pricing calibration reports.

This seam intentionally does not publish files. The ordinary NPV plus
cashflow route still writes through its legacy report path and has no
transactional generation receipt, so callers must not treat these staged
companions as an ordinary CLI result.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Mapping
from xml.etree import ElementTree as ET

from ingot.adapters.ore_run_paths import OreRunPaths
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.adapters.report_inputs.source_calibration_scope import (
    PricingCalibrationEvidence,
    PricingCalibrationScope,
    build_pricing_scope_yield_evidence,
    resolve_pricing_calibration_scope,
)
from ingot.reports.market_calibration import (
    MARKET_CALIBRATION_FILENAME,
    render_yield_calibration_report,
)
from ingot.reports.market_calibration_full import (
    MARKET_CALIBRATION_CASHFLOWS_FILENAME,
    render_calibration_cashflows,
)


@dataclass(frozen=True, slots=True)
class CalibrationReportStage:
    """A request-owned in-memory result, never a publication receipt."""

    status: Literal["STAGED", "NOT_REQUESTED", "DEFERRED"]
    files: Mapping[str, str]
    blockers: tuple[str, ...] = ()
    source_hashes: tuple[tuple[str, str], ...] = ()
    coverage: tuple[dict[str, object], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "files", MappingProxyType(dict(self.files)))
        object.__setattr__(self, "blockers", tuple(self.blockers))
        object.__setattr__(self, "source_hashes", tuple(self.source_hashes))
        object.__setattr__(self, "coverage", tuple(MappingProxyType(dict(row)) for row in self.coverage))


def _report_names(entrypoint: Path) -> tuple[str, ...]:
    root = ET.parse(entrypoint).getroot()
    request = read_ore_report_request(root)
    active = request.active_by_name
    if set(active) != {"cashflow", "npv"}:
        raise ValueError("active report request is outside the NPV plus cashflow staging scope")
    return (
        active["cashflow"].output_file("cashflow.csv"),
        active["npv"].output_file("npv.csv"),
    )


def _collisions(report_names: tuple[str, ...], owned_names: tuple[str, ...]) -> tuple[str, ...]:
    proposed = (MARKET_CALIBRATION_FILENAME, MARKET_CALIBRATION_CASHFLOWS_FILENAME)
    labels = [*report_names, *owned_names]
    folded: dict[str, str] = {}
    for label in labels:
        key = str(Path(label)).casefold()
        if key in folded:
            return (f"requested or owned report labels collide: {folded[key]!r} and {label!r}",)
        folded[key] = label
    collisions = [name for name in proposed if name.casefold() in folded]
    if collisions:
        return ("calibration companions collide with requested or owned reports: "
                + ", ".join(sorted(collisions)),)
    return ()


def render_pricing_scope_calibration_stage(
    scope: PricingCalibrationScope,
    evidence: PricingCalibrationEvidence,
    *,
    report_names: tuple[str, ...],
    owned_report_names: tuple[str, ...] = (),
) -> CalibrationReportStage:
    """Render both native companions from already-built scoped evidence.

    The returned mapping is staged only. No file is opened or replaced here.
    """
    collision = _collisions(tuple(report_names), tuple(owned_report_names))
    if collision:
        return CalibrationReportStage("DEFERRED", {}, collision)
    if evidence.scope != scope:
        return CalibrationReportStage("DEFERRED", {},
                                      ("calibration evidence belongs to another request scope",))
    required_ids = tuple(selection.curve_id for selection in scope.selections)
    # Coverage records use references while the native cashflow report schema
    # requires market object IDs. Resolve helper-free selections explicitly.
    empty_curve_ids = tuple(selection.curve_id for selection in scope.selections
                            if any(row.get("reference") == selection.reference
                                   and row.get("helper_free") for row in evidence.coverage))
    try:
        details = render_yield_calibration_report(
            evidence.details, required_curve_ids=required_ids,
            precision=scope.calibration_precision,
        )
        flows = render_calibration_cashflows(
            evidence.helper_cashflows, required_curve_ids=required_ids,
            empty_curve_ids=empty_curve_ids,
        )
    except (ValueError, RuntimeError, ArithmeticError, TypeError) as exc:
        hashes = tuple(sorted({"oreXml": scope.entrypoint_sha256, **dict(evidence.source_hashes)}.items()))
        return CalibrationReportStage("DEFERRED", {}, (str(exc),), hashes,
                                      evidence.coverage)
    hashes = tuple(sorted({"oreXml": scope.entrypoint_sha256, **dict(evidence.source_hashes)}.items()))
    return CalibrationReportStage(
        "STAGED",
        {
            MARKET_CALIBRATION_FILENAME: details,
            MARKET_CALIBRATION_CASHFLOWS_FILENAME: flows,
        },
        (), hashes, evidence.coverage,
    )


def stage_pricing_scope_calibration_reports(
    entrypoint: str | Path,
    *,
    owned_report_names: tuple[str, ...] = (), paths: OreRunPaths | None = None,
) -> CalibrationReportStage:
    """Resolve and stage eligible yield companions without publishing them.

    This is deliberately not wired to the ordinary CLI. In particular it has
    no stale-file ownership policy and cannot atomically publish with NPV or
    cashflow output.
    """
    try:
        scope = resolve_pricing_calibration_scope(entrypoint, paths=paths)
        if not scope.calibration_requested:
            return CalibrationReportStage("NOT_REQUESTED", {}, scope.blockers)
        if not scope.supported:
            return CalibrationReportStage("DEFERRED", {}, scope.blockers)
        names = _report_names(scope.entrypoint)
        collision = _collisions(names, tuple(owned_report_names))
        if collision:
            return CalibrationReportStage("DEFERRED", {}, collision)
        evidence = build_pricing_scope_yield_evidence(scope)
        return render_pricing_scope_calibration_stage(
            scope, evidence, report_names=names, owned_report_names=owned_report_names,
        )
    except (ValueError, RuntimeError, ArithmeticError, TypeError, OSError, KeyError,
            ET.ParseError) as exc:
        return CalibrationReportStage("DEFERRED", {}, (str(exc),))
