"""Publish available reports from the source-bound DiscountRatio route."""
from __future__ import annotations

from pathlib import Path

from ingot.adapters.report_inputs.curvebuilding_discountratio_contracts import (
    CurveBuildingDiscountRatioExample,
)
from ingot.reports.curves import render_curves_csv
from ingot.reports.publication import publish_report_generation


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
) -> dict[str, object]:
    """Publish one transactional generation with the selected source lineage."""
    output_dir = Path(output_dir).resolve()
    reports = dict(available_report_contents(example))
    metadata = {
        "capability": "curvebuilding_discount_ratio",
        "scope": "source-bound DiscountRatio curvebuilding reports",
        "source_commit": example.source_commit,
        "source_sha256": dict(example.source_sha256),
        "ratio_bindings": [
            {"curve_id": binding.curve_id, "coordinates": [
                {"role": item.role, "reference": item.reference,
                 "reference_date": item.reference_date.isoformat(),
                 "day_counter": item.day_counter, "knot_times": item.knot_times}
                for item in binding.coordinates]}
            for binding in example.ratio_bindings
        ],
        "requested_analytics": ("npv", "cashflow", "curves") + (
            ("market_calibration",) if example.coverage.request.output_todays_market_calibration else ()),
        "complete": example.complete,
        "unsupported_outputs": example.unsupported_outputs,
    }
    names = publish_report_generation(
        reports, output_dir, manifest_name="ingot_original_report_manifest.json",
        schema="ingot-original-cli-report-manifest-v2", metadata=metadata)
    return {"published_report_names": names, "output_path": str(output_dir),
            "ordinary_request_complete": example.complete,
            "core_analytics_complete": example.complete,
            "diagnostic": "" if example.complete else "DiscountRatio request is incomplete"}


def run_discountratio_reports(
    example: CurveBuildingDiscountRatioExample,
    output_dir: Path,
) -> dict[str, object]:
    """Publish available reports and expose the incomplete original request."""
    publication = publish_reports(example, output_dir)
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
        **publication,
        "blocked_analytics": blocked,
        "unavailable_report_details": blocked,
    }


__all__ = ["available_report_contents", "publish_reports", "run_discountratio_reports"]
