"""Route configured original sensitivity requests to a verified report scope."""
from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.report_inputs.market_risk_ordinary_partitions import (
    _append_ordinary_partition, ordinary_report_scope, price_ordinary_partitions,
)
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.adapters.report_inputs.market_risk_capfloor_ordinary import (
    price_market_risk_ordinary_capfloors,
)
from ingot.adapters.report_inputs.market_risk_ordinary_curves import (
    build_market_risk_ordinary_curves_report,
)
from ingot.adapters.report_inputs.market_risk_combined import build_combined_market_risk_reports
from ingot.adapters.report_inputs.market_risk_sensitivity import build_market_risk_sensitivity_report
from ingot.adapters.risk_inputs.market_risk import audit_market_risk_entrypoint
from ingot.adapters.risk_inputs.market_risk_rates_fx_scope import build_market_risk_rates_fx_scope
from ingot.adapters.risk_inputs.market_risk_scope import (
    _parameters, reprice_market_risk_node_scope,
)
from ingot.adapters.risk_inputs.market_risk_ordinary_pricing import price_market_risk_ordinary_scope
from ingot.adapters.risk_inputs.ore_market_risk_combined import reprice_combined_market_risk_scope
from ingot.domain import FXForward
from ingot.errors import UnsupportedInputError
from ingot.reports.ore_csv import (
    render_pricing_result_cashflow_csv, render_pricing_result_npv_csv,
)
from ingot.reports.ore_cashflow import OreCashflowNumberFormat, render_ore_cashflow_report
from ingot.reports.ore_npv import OreNpvNumberFormat, render_ore_npv_report
from ingot.reports.market_risk_sensitivity import render_market_risk_sensitivity_report
from ingot.reports.publication import report_filename


def _merge_ordinary_pricing_reports(source, files, complete, artifacts):
    """Keep full-book destinations exclusive; publish scoped ordinary rows separately."""
    root = ET.parse(source).getroot()
    request = read_ore_report_request(root)
    required = tuple(name for name in ("npv", "cashflow")
                     if name in request.active_by_name)
    curves_requested = "curves" in request.active_by_name
    if not required and not curves_requested:
        return files, complete, tuple(artifacts)

    audit = audit_market_risk_entrypoint(source)
    source_trade_ids = tuple(trade_id for trade_id, _ in audit.portfolio_trade_types)
    scope = build_market_risk_rates_fx_scope(
        source, include_swap_extensions=True, include_ordinary_ois=True)
    full_scope = (bool(source_trade_ids)
                  and scope.selected_trade_ids == source_trade_ids
                  and not scope.excluded_trades)
    ordinary, pricing_blocker = None, ""
    if scope.selected_trade_ids and (required or full_scope or curves_requested):
        try:
            ordinary = price_market_risk_ordinary_scope(source, scope=scope)
        except UnsupportedInputError as exc:
            if full_scope:
                raise
            pricing_blocker = str(exc)
    result_files = dict(files)
    result_artifacts = [dict(row) for row in artifacts]
    statuses = {}
    excluded = dict(scope.excluded_trades)
    extra_npvs, extra_cashflows = (price_ordinary_partitions(source, root, scope, audit, excluded)
                                 if required and not full_scope else ((), ()))
    configured_names = {
        request.by_name[kind].output_file(default).casefold()
        for kind, default in (("npv", "npv.csv"), ("cashflow", "flows.csv"),
                              ("curves", "curves.csv"))
        if kind in request.active_by_name
    }
    for analytic in required:
        output_name = request.by_name[analytic].output_file(
            "npv.csv" if analytic == "npv" else "flows.csv")
        status, count, content, reason = "DEFERRED", None, None, ""
        extra = extra_npvs if analytic == "npv" else extra_cashflows
        computed_ids, complete_report = ordinary_report_scope(
            source_trade_ids, scope.selected_trade_ids if ordinary is not None else (),
            extra, one_row_per_trade=analytic == "npv")
        destination = output_name
        if not complete_report:
            name = Path(output_name)
            destination = f"{name.stem}_supported{name.suffix or '.csv'}"
        scope_reason = (f"ordinary pricing scope covers {len(computed_ids)} of "
                        f"{len(source_trade_ids)} source trades")
        if not computed_ids:
            reason = f"{scope_reason}; {pricing_blocker}" if pricing_blocker else scope_reason
        elif (destination.casefold() in {name.casefold() for name in result_files}
              or not complete_report and destination.casefold() in configured_names):
            reason = "ordinary report destination collides with another requested report"
        elif not report_filename(output_name):
            reason = "ordinary report destination is not a supported filename"
        elif (not full_scope and analytic == "npv"
              and (request.by_name[analytic].parameter("additionalResults", "N") or "N")
              .strip().upper() not in {"N", "NO", "FALSE", "0"}):
            reason = "additional results are unsupported in this scoped ordinary report"
        elif (not full_scope and analytic == "cashflow"
              and (request.by_name[analytic].parameter("includePastCashflows", "N") or "N")
              .strip().upper() not in {"N", "NO", "FALSE", "0"}):
            reason = "past cashflows are unsupported in this scoped ordinary report"
        elif analytic == "npv":
            if ordinary is not None:
                content = render_pricing_result_npv_csv(ordinary.result)
                count = len(ordinary.result.valuations)
            else:
                count = 0
            if extra:
                additional = render_ore_npv_report(
                    sorted(extra, key=lambda row: row.trade_id),
                    number_format=OreNpvNumberFormat.SOURCE_FIXED)
                content = _append_ordinary_partition(content, additional)
                count += len(extra)
            status = "COMPLETE"
        elif ordinary is not None and any(isinstance(trade, FXForward) and trade.settlement != "Physical"
                 for trade in ordinary.result.trades):
            reason = "cash-settled FX-forward cashflow rows are unsupported"
        else:
            if ordinary is not None:
                content = render_pricing_result_cashflow_csv(
                    ordinary.result, evaluated_fx_forwards=ordinary.evaluated_fx_forwards,
                    native_order=True)
                count = len(ordinary.result.cashflows) + 2 * len(ordinary.evaluated_fx_forwards)
            else:
                count = 0
            if extra:
                additional = render_ore_cashflow_report(
                    sorted(extra, key=lambda row: (row.trade_id, row.leg_no, row.cashflow_no)),
                    number_format=OreCashflowNumberFormat.SOURCE_FIXED)
                content = _append_ordinary_partition(content, additional)
                count += len(extra)
            status = "COMPLETE"

        if content is not None:
            result_files[destination] = content
            if not complete_report:
                status, reason = "PARTIAL", scope_reason
        if not full_scope:
            for trade_id, _ in audit.portfolio_trade_types:
                blocker = excluded.get(trade_id)
                computed = trade_id in computed_ids and content is not None
                result_artifacts.append({
                    "name": f"ordinary_trade:{analytic}/{trade_id}",
                    "analytic": analytic, "requested": True,
                    "status": "COMPUTED" if computed else "DEFERRED",
                    "output_files": (destination,) if computed else (),
                    "row_count": None,
                    "blockers": () if computed else (blocker or reason,),
                })
        statuses[analytic] = status
        for row in result_artifacts:
            if row.get("name") in {f"analytic_output:{analytic}/{output_name}",
                                    f"analytic:{analytic}"}:
                row.update(status=status, output_files=(destination,) if content is not None else (),
                           row_count=count, blockers=(reason,) if reason else ())
        expected_names = {f"analytic_output:{analytic}/{output_name}", f"analytic:{analytic}"}
        present = {row.get("name") for row in result_artifacts}
        for name in expected_names - present:
            result_artifacts.append({
                "name": name, "analytic": analytic, "requested": True,
                "status": status, "output_files": (destination,) if content is not None else (),
                "row_count": count, "blockers": (reason,) if reason else (),
            })

    if curves_requested:
        curves_request = request.by_name["curves"]
        curve_name = curves_request.output_file("curves.csv")
        curves_status, curves_reason, curves_content = "DEFERRED", "", None
        curves_report = None
        if not report_filename(curve_name):
            curves_reason = "curves report destination is not a supported filename"
        elif ordinary is None:
            curves_reason = ("ordinary pricing market is unavailable for the curves report"
                             + (f": {pricing_blocker}" if pricing_blocker else ""))
        else:
            curves_report = build_market_risk_ordinary_curves_report(source, ordinary)
            if curves_report is None:
                curves_reason = "curves analytic is not active"
            elif curves_report.full_report:
                curves_content = curves_report.files.get(curve_name)
                curves_status = "COMPLETE" if curves_content is not None else "DEFERRED"
                if curves_content is None:
                    curves_reason = "complete selected-market curves report was not rendered"
            else:
                curves_reason = (
                    f"selected ordinary pricing market computes {len(curves_report.supported_columns)} "
                    f"of {len(curves_report.supported_columns) + len(curves_report.unsupported_columns)} "
                    "requested curve columns; see supported and coverage diagnostics")
            if curves_report is not None and not curves_report.full_report:
                diagnostics = dict(curves_report.files)
                collisions = {name.casefold() for name in diagnostics} & {
                    name.casefold() for name in result_files}
                if collisions:
                    curves_reason += f"; diagnostic output collision: {', '.join(sorted(collisions))}"
                    diagnostics = {}
                result_files.update(diagnostics)
                for name in diagnostics:
                    result_artifacts.append({
                        "name": f"analytic_output:curves/{name}",
                        "analytic": "curves", "requested": True,
                        "status": "PARTIAL" if name.endswith("_supported.csv") else "COMPLETE",
                        "output_files": (name,),
                        "row_count": (curves_report.coverage_row_count
                                      if name.endswith("_coverage.csv")
                                      else curves_report.grid_rows),
                        "blockers": (curves_reason,) if name.endswith("_supported.csv") else (),
                    })
        if curves_content is not None:
            collision = curve_name.casefold() in {name.casefold() for name in result_files}
            if collision:
                curves_status, curves_content = "DEFERRED", None
                curves_reason = "curves report destination collides with another requested report"
            else:
                result_files[curve_name] = curves_content
        for row in result_artifacts:
            if row.get("name") in {f"analytic_output:curves/{curve_name}", "analytic:curves"}:
                row.update(status=curves_status,
                           output_files=(curve_name,) if curves_content is not None else (),
                           row_count=curves_report.grid_rows if curves_content is not None else None,
                           blockers=(curves_reason,) if curves_reason else ())
        present = {row.get("name") for row in result_artifacts}
        for name in {f"analytic_output:curves/{curve_name}", "analytic:curves"} - present:
            result_artifacts.append({
                "name": name, "analytic": "curves", "requested": True,
                "status": curves_status,
                "output_files": (curve_name,) if curves_content is not None else (),
                "row_count": curves_report.grid_rows if curves_content is not None else None,
                "blockers": (curves_reason,) if curves_reason else (),
            })

    complete = bool(complete and all(value == "COMPLETE" for value in statuses.values()))
    if curves_requested:
        complete = bool(complete and curves_status == "COMPLETE")
    return result_files, complete, tuple(result_artifacts)


def build_market_risk_cli_reports(source: Path):
    """Select the source's configured scope before calculation, never on failure.

    Original mixed rates/FX par requests consume the combined source state.
    Narrow raw sensitivity requests retain the separately validated smaller
    node scope. An error in a selected combined calculation is not hidden by
    falling back to a partial result from a different pricing universe.
    """
    root = ET.parse(source).getroot()
    audit = audit_market_risk_entrypoint(source)
    source_trade_types = {kind for _trade_id, kind in audit.portfolio_trade_types}
    active_types = tuple(
        (node.get("type") or "").strip()
        for node in root.findall("./Analytics/Analytic")
        if (node.findtext("./Parameter[@name='active']") or "").strip().casefold()
        in {"y", "true", "1"}
    )
    # Ordinary cap/floor valuation is a pricing-role route. Keep its result
    # available without running the separate simulation/sensitivity builder.
    if (source_trade_types == {"CapFloor"} and "sensitivity" in active_types
            and "npv" in active_types):
        ordinary = price_market_risk_ordinary_capfloors(source)
        report_request = read_ore_report_request(root)
        files = {}
        artifacts = []
        requested_output_owners = {}
        for node in root.findall("./Analytics/Analytic"):
            if ((node.findtext("./Parameter[@name='active']") or "").strip().casefold()
                    not in {"y", "true", "1"}):
                continue
            owner = (node.get("type") or "").strip()
            for parameter in node.findall("./Parameter"):
                if parameter.get("name") == "outputFileName" or (parameter.get("name") or "").endswith("OutputFile"):
                    requested_output_owners.setdefault((parameter.text or "").strip().casefold(), set()).add(owner)
        blocker = ("ordinary cap/floor pricing reports use the selected pricing market; "
                   "simulation sensitivity remains deferred on this route")
        for analytic in active_types:
            if analytic in {"npv", "cashflow"} and analytic in report_request.active_by_name:
                default_name = "npv.csv" if analytic == "npv" else "flows.csv"
                filename = report_request.by_name[analytic].output_file(default_name)
                if (not report_filename(filename)
                        or requested_output_owners.get(filename.casefold(), set()) - {analytic}
                        or filename.casefold() in {name.casefold() for name in files}):
                    raise ValueError("ordinary cap/floor report destinations are unsafe or colliding")
                if analytic == "npv":
                    content = render_ore_npv_report(
                        ordinary.npv_rows, number_format=OreNpvNumberFormat.SOURCE_FIXED)
                    files[filename] = content
                    artifacts.extend((
                        {"name": f"analytic:{analytic}", "analytic": analytic,
                         "requested": True, "status": "COMPLETE", "output_files": (filename,),
                         "row_count": len(ordinary.npv_rows), "blockers": ()},
                        {"name": f"analytic_output:{analytic}/{filename}", "analytic": analytic,
                         "requested": True, "status": "COMPLETE", "output_files": (filename,),
                         "row_count": len(ordinary.npv_rows), "blockers": ()},
                    ))
                else:
                    flow_blocker = (
                        "ordinary cap/floor cashflows are deferred: optionlet coupon/PV rows "
                        "have not passed the existing native report tolerance gate")
                    artifacts.extend((
                        {"name": f"analytic:{analytic}", "analytic": analytic,
                         "requested": True, "status": "DEFERRED", "output_files": (),
                         "row_count": None, "blockers": (flow_blocker,)},
                        {"name": f"analytic_output:{analytic}/{filename}", "analytic": analytic,
                         "requested": True, "status": "DEFERRED", "output_files": (),
                         "row_count": None, "blockers": (flow_blocker,)},
                    ))
            else:
                artifacts.append({
                    "name": f"analytic:{analytic}", "analytic": analytic,
                    "requested": True, "status": "DEFERRED", "output_files": (),
                    "row_count": None, "blockers": (blocker,),
                })
                node = next(row for row in root.findall("./Analytics/Analytic")
                            if (row.get("type") or "").strip() == analytic)
                for parameter in node.findall("./Parameter"):
                    if (parameter.get("name") == "outputFileName"
                            or (parameter.get("name") or "").endswith("OutputFile")):
                        filename = (parameter.text or "").strip()
                        artifacts.append({
                            "name": f"analytic_output:{analytic}/{filename}",
                            "analytic": analytic, "requested": True,
                            "status": "DEFERRED", "output_files": (),
                            "row_count": None, "blockers": (blocker,),
                        })
        return (files, active_types, False,
                "ordinary cap/floor pricing market; sensitivity analytics deferred",
                tuple(artifacts))

    nodes = [row for row in root.findall("./Analytics/Analytic") if row.get("type")=="sensitivity"
             and (row.findtext("./Parameter[@name='active']") or "").casefold() in {"y","true","1"}]
    controls = _parameters(nodes[0], "sensitivity") if len(nodes)==1 else {}
    trade_types = source_trade_types
    if controls.get("parSensitivity", "N").casefold() in {"y","true","1"} and "FxForward" in trade_types:
        report = build_combined_market_risk_reports(reprice_combined_market_risk_scope(source))
        files, complete, artifacts = _merge_ordinary_pricing_reports(
            source, report.files, report.complete, report.artifacts)
        return files, report.active_analytics, complete, report.scope_description, artifacts
    value = reprice_market_risk_node_scope(source)
    report = build_market_risk_sensitivity_report(value)
    rendered = render_market_risk_sensitivity_report(report)
    coverage = tuple({
        "name": f"{row.category}:{row.identifier}", "analytic": row.category,
        "requested": True, "status": row.status.upper(), "output_files": (), "row_count": None,
        "blockers": (row.detail,) if row.status not in {"computed", "applied"} else (),
    } for row in report.coverage)
    complete = all(row.status == "computed" for row in report.coverage if row.category == "analytic")
    files, complete, artifacts = _merge_ordinary_pricing_reports(
        source, rendered.files, complete, coverage)
    return files, value.scope.active_analytics, complete, value.scope.scope_description, artifacts
