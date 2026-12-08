"""Assemble computed linear/curves reports with explicit original request scope."""
from __future__ import annotations

from pathlib import Path

from ingot.adapters.report_inputs.curvebuilding import inspect_curvebuilding_curves_report
from ingot.adapters.report_inputs.curvebuilding_portfolio import price_curvebuilding_portfolio
from ingot.adapters.report_inputs.curvebuilding_reports import build_curvebuilding_scoped_reports


def build_curvebuilding_bundle(source: Path, bundle):
    """Publish full computed curves and truthful scoped portfolio reports.

    The generic report lifecycle receives each file's actual coverage and
    explicitly unavailable rows; the presence of a CSV never establishes
    unqualified original request completion.
    """
    curves = inspect_curvebuilding_curves_report(source)
    portfolio = price_curvebuilding_portfolio(source)
    scoped = build_curvebuilding_scoped_reports(portfolio, curves)
    reports = {**scoped.reports, **scoped.diagnostic_reports}
    deferred = tuple(f"unsupported trade {trade_id}" for trade_id in scoped.deferred_trade_ids)
    duplicates = tuple(f"duplicate source trade row {trade_id}" for trade_id in scoped.duplicate_trade_row_ids)
    artifact_rows = []
    analytics = {filename: analytic for analytic, filename in portfolio.active_output_files.items()}
    for name in scoped.requested_files:
        analytic = analytics.get(name, "market_calibration")
        if name in scoped.unavailable_reports:
            status = "UNSUPPORTED"
            blockers = (scoped.unavailable_reports[name],)
            files = ()
        else:
            blockers = (
                (*deferred, *duplicates) if analytic in {"npv", "cashflow"} else
                tuple(f"unsupported curve {name}" for name in scoped.unsupported_curve_columns)
                if analytic == "curves" else ()
            )
            status = "PARTIAL" if blockers else "COMPLETE"
            files = (name,)
        artifact_rows.append({
            "name": name, "analytic": analytic, "requested": True, "status": status,
            "output_files": files, "row_count": scoped.data_rows.get(name),
            "blockers": blockers, "source_sha256": dict(scoped.source_sha256),
        })
    return bundle(
        "curvebuilding_scoped_reports", source, portfolio.active_analytics, reports,
        scoped.complete_for_raw_request,
        "source-bound deterministic portfolio excerpt and configured curves",
        artifact_rows,
    )
