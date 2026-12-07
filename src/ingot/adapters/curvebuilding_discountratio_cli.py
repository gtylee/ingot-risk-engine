"""Publish available reports from the source-bound DiscountRatio route."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile

from ingot.adapters.report_inputs.curvebuilding_discountratio_contracts import (
    CurveBuildingDiscountRatioExample,
)
from ingot.reports.curves import render_curves_csv


_CALIBRATION_REPORT = "todaysmarketcalibration.csv"
_CALIBRATION_CASHFLOWS_REPORT = "todaysmarketcalibration_cashflows.csv"


def available_report_contents(
    example: CurveBuildingDiscountRatioExample,
) -> tuple[tuple[str, str], ...]:
    """Return only reports the current source calculations actually produced."""
    names = dict(example.report_output_names)
    reports = [
        (names["npv"], example.npv_report),
        (names["cashflow"], example.cashflow_report),
        (names["curves"], render_curves_csv(example.coverage.report_values)),
    ]
    if example.coverage.request.output_todays_market_calibration:
        reports.append((_CALIBRATION_REPORT, example.market_calibration_report))
        if example.market_calibration_cashflows_report is not None:
            reports.append((_CALIBRATION_CASHFLOWS_REPORT,
                            example.market_calibration_cashflows_report))
    if len({name for name, _ in reports}) != len(reports):
        raise ValueError("DiscountRatio report output names collide")
    return tuple(reports)


def publish_reports(
    example: CurveBuildingDiscountRatioExample,
    output_dir: Path,
) -> tuple[str, ...]:
    """Atomically publish the available report subset after name validation."""
    output_dir = Path(output_dir).resolve()
    rendered: list[tuple[Path, str]] = []
    for filename, content in available_report_contents(example):
        name = Path(filename)
        if not filename or name.name != filename or filename in {".", ".."}:
            raise ValueError(f"report destination must be a plain filename: {filename!r}")
        target = output_dir / name
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise ValueError(f"report destination must be a regular file: {target}")
        rendered.append((target, content))

    staged: list[tuple[Path, Path]] = []
    try:
        for target, content in rendered:
            target.parent.mkdir(parents=True, exist_ok=True)
            descriptor, temporary = tempfile.mkstemp(
                prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
            temporary_path = Path(temporary)
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
                stream.write(content)
            staged.append((temporary_path, target))
        for temporary, target in staged:
            os.replace(temporary, target)
    finally:
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)
    return tuple(target.name for target, _ in rendered)


def run_discountratio_reports(
    example: CurveBuildingDiscountRatioExample,
    output_dir: Path,
) -> dict[str, object]:
    """Publish available reports and expose the incomplete original request."""
    published = publish_reports(example, output_dir)
    unavailable = [
        (_CALIBRATION_CASHFLOWS_REPORT, detail)
        for detail in example.unsupported_outputs
    ]
    if example.coverage.market_calibration_blocker and not unavailable:
        unavailable.append((
            _CALIBRATION_CASHFLOWS_REPORT,
            example.coverage.market_calibration_blocker,
        ))
    if not example.complete and not unavailable:
        unavailable.append((
            "requested analytics",
            "the source-bound result does not satisfy the complete request contract",
        ))
    blocked = tuple(unavailable)
    return {
        "ordinary_request_complete": example.complete,
        "blocked_analytics": blocked,
        "unavailable_report_details": blocked,
        "published_report_names": published,
        "output_path": str(Path(output_dir).resolve()),
    }


__all__ = ["available_report_contents", "publish_reports", "run_discountratio_reports"]
