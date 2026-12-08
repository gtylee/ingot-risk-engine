"""Route configured original sensitivity requests to a verified report scope."""
from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.report_inputs.market_risk_combined import build_combined_market_risk_reports
from ingot.adapters.report_inputs.market_risk_sensitivity import build_market_risk_sensitivity_report
from ingot.adapters.risk_inputs.market_risk import audit_market_risk_entrypoint
from ingot.adapters.risk_inputs.market_risk_scope import reprice_market_risk_node_scope, _parameters
from ingot.adapters.risk_inputs.ore_market_risk_combined import reprice_combined_market_risk_scope
from ingot.reports.market_risk_sensitivity import render_market_risk_sensitivity_report


def build_market_risk_cli_reports(source: Path):
    """Select the source's configured scope before calculation, never on failure.

    Original mixed rates/FX par requests consume the combined source state.
    Narrow raw sensitivity requests retain the separately validated smaller
    node scope. An error in a selected combined calculation is not hidden by
    falling back to a partial result from a different pricing universe.
    """
    root = ET.parse(source).getroot()
    nodes = [row for row in root.findall("./Analytics/Analytic") if row.get("type")=="sensitivity"
             and (row.findtext("./Parameter[@name='active']") or "").casefold() in {"y","true","1"}]
    controls = _parameters(nodes[0], "sensitivity") if len(nodes)==1 else {}
    trade_types = {kind for _, kind in audit_market_risk_entrypoint(source).portfolio_trade_types}
    if controls.get("parSensitivity", "N").casefold() in {"y","true","1"} and "FxForward" in trade_types:
        report = build_combined_market_risk_reports(reprice_combined_market_risk_scope(source))
        return report.files, report.active_analytics, report.complete, report.scope_description, report.artifacts
    value = reprice_market_risk_node_scope(source)
    report = build_market_risk_sensitivity_report(value)
    rendered = render_market_risk_sensitivity_report(report)
    coverage = tuple({
        "name": f"{row.category}:{row.identifier}", "analytic": row.category,
        "requested": True, "status": row.status.upper(), "output_files": (), "row_count": None,
        "blockers": (row.detail,) if row.status not in {"computed", "applied"} else (),
    } for row in report.coverage)
    complete = all(row.status == "computed" for row in report.coverage if row.category == "analytic")
    return rendered.files, value.scope.active_analytics, complete, value.scope.scope_description, coverage
