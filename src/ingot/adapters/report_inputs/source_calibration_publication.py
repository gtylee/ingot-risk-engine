"""Attach source-built calibration diagnostics without changing original analytics."""
from __future__ import annotations

from dataclasses import replace
import json

from ingot.adapters.report_inputs.source_calibration_reports import (
    CALIBRATION_COVERAGE_FILENAME, build_requested_source_calibration_reports,
    requested_source_calibration_spec,
)
from ingot.reports.market_calibration import MARKET_CALIBRATION_FILENAME
from ingot.reports.market_calibration_full import MARKET_CALIBRATION_CASHFLOWS_FILENAME


def attach_source_calibration_reports(bundle, *, volatility_assembly=None):
    """Keep publication transactional and explicitly distinguish scoped results."""
    if bundle.error or not bundle.reports:
        return bundle
    if "curves" not in bundle.requested_analytics:
        return bundle
    expected_names = {MARKET_CALIBRATION_FILENAME, MARKET_CALIBRATION_CASHFLOWS_FILENAME}
    try:
        requested = requested_source_calibration_spec(bundle.entrypoint.read_bytes())
        if requested is None:
            return bundle
        result = build_requested_source_calibration_reports(bundle.entrypoint)
        if result is None:
            raise ValueError("requested today's-market calibration reports were not produced")
    except (ValueError, RuntimeError, ArithmeticError, OSError, KeyError) as exc:
        # Keep all successfully computed files, but never promote a source
        # request with a missing required companion to complete. Malformed
        # active curves parameters are also a requested/reportability failure.
        artifact = dict(name="market_calibration", analytic="curves",
                        requested=True, status="UNSUPPORTED",
                        output_files=(), row_count=None, blockers=(str(exc),),
                        unavailable_native_outputs=tuple(sorted(expected_names)))
        return replace(bundle, artifacts=(*bundle.artifacts, artifact), complete=False)
    if set(bundle.reports) & set(result.files):
        raise ValueError("raw calibration report collides with a source output")
    reports = {**bundle.reports, **result.files}
    artifacts = []
    # Replace a stale unsupported companion artifact when it exists. The
    # broader curves gate (inflation/credit/other outputs) stays unchanged.
    for row in bundle.artifacts:
        if set(row.get("output_files", ())) == expected_names:
            continue
        artifacts.append(dict(row))
    blockers = (() if result.complete else (
        "scoped rates calibration companions are published; missing source "
        "objects or helper ledgers are identified in calibration coverage",
    ))
    artifact = dict(name="market_calibration", analytic="curves", requested=True,
                    status="COMPLETE" if result.complete else "PARTIAL",
                    output_files=tuple(result.files), row_count=None, blockers=blockers,
                    coverage_file=CALIBRATION_COVERAGE_FILENAME,
                    unavailable_native_outputs=tuple(sorted(expected_names - set(result.files))))
    artifacts.append(artifact)
    if bundle.capability == "exposure_linear_lgm_original" and not result.complete:
        from ingot.adapters.report_inputs.source_volatility_reports import (
            VOL_CALIBRATION_COVERAGE_FILENAME, build_source_volatility_reports,
        )

        expected_source = json.loads(result.files[CALIBRATION_COVERAGE_FILENAME])["source_sha256"]
        vol = build_source_volatility_reports(
            bundle.entrypoint, expected_source=expected_source, assembly=volatility_assembly)
        if vol is not None:
            if set(reports) & set(vol.files):
                raise ValueError("scoped volatility report collides with a source output")
            reports.update(vol.files)
            artifacts.append(dict(
                name="market_calibration_volatility_scoped", analytic="curves", requested=True,
                status="PARTIAL", output_files=tuple(vol.files), row_count=vol.row_count,
                blockers=vol.blockers or ("scoped volatility metadata only; not full market calibration",),
                coverage_file=VOL_CALIBRATION_COVERAGE_FILENAME,
            ))
    # A companion calculation cannot silently promote a bundle whose original
    # route was incomplete for another reason.
    return replace(bundle, reports=reports, artifacts=tuple(artifacts),
                   complete=bundle.complete and result.complete)
