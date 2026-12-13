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
    from ingot.ore_definitions.npv import parse_npv_report_config

    npv = parse_npv_report_config(source)
    nodes = [row for row in root.findall("./Analytics/Analytic") if row.get("type")=="sensitivity"
             and (row.findtext("./Parameter[@name='active']") or "").casefold() in {"y","true","1"}]
    controls = _parameters(nodes[0], "sensitivity") if len(nodes)==1 else {}
    trade_types = {kind for _, kind in audit_market_risk_entrypoint(source).portfolio_trade_types}
    if controls.get("parSensitivity", "N").casefold() in {"y","true","1"} and "FxForward" in trade_types:
        report = build_combined_market_risk_reports(reprice_combined_market_risk_scope(source))
        files, active, complete, description, coverage = (
            report.files, report.active_analytics, report.complete, report.scope_description,
            report.artifacts)
    else:
        value = reprice_market_risk_node_scope(source)
        report = build_market_risk_sensitivity_report(value)
        rendered = render_market_risk_sensitivity_report(report)
        coverage = tuple({
            "name": f"{row.category}:{row.identifier}", "analytic": row.category,
            "requested": True, "status": row.status.upper(), "output_files": (), "row_count": None,
            "blockers": (row.detail,) if row.status not in {"computed", "applied"} else (),
        } for row in report.coverage)
        complete = all(row.status == "computed" for row in report.coverage if row.category == "analytic")
        files, active, description = (
            rendered.files, value.scope.active_analytics, value.scope.scope_description)

    # NPV additionalResults is an independently requested native report in a
    # MarketRisk run. Reuse the ordinary source-selected product producers;
    # publish the report only when their typed rows cover the entire portfolio.
    if npv.additional_results:
        from ingot.adapters.report_inputs.market_risk_additional_results import (
            build_market_risk_additional_results,
        )

        name = "additional_results.csv"
        try:
            content = build_market_risk_additional_results(source)
            active_output_names = {
                value.casefold()
                for node in root.findall("./Analytics/Analytic")
                if (node.findtext("./Parameter[@name='active']") or "").strip().upper() == "Y"
                for key, value in _parameters(node, f"analytic {node.get('type', '')}").items()
                if key == "outputFileName" or key.endswith("OutputFile")
            }
            if (name.casefold() in active_output_names
                    or any(filename.casefold() == name.casefold() for filename in files)):
                raise ValueError("additional_results.csv collides with another requested MarketRisk output")
            files = {**files, name: content}
            coverage = (*coverage, {
                "name": f"npv/{name}", "analytic": "npv", "requested": True,
                "status": "COMPLETE", "output_files": (name,),
                "row_count": len(content.splitlines()) - 1, "blockers": (),
            })
        except (OSError, RuntimeError, ValueError) as exc:
            complete = False
            coverage = (*coverage, {
                "name": f"npv/{name}", "analytic": "npv", "requested": True,
                "status": "UNSUPPORTED", "output_files": (), "row_count": None,
                "blockers": (str(exc),),
            })
    return files, active, complete, description, coverage
