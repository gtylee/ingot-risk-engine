"""Narrow aligned raw-risk report for source-only cap/floor MarketRisk books."""
from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.risk_inputs.market_risk_capfloor import reprice_market_risk_capfloor
from ingot.adapters.risk_inputs.market_risk_scope import _parameters
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.reports.ore_request import OreOptionStatus
from ingot.reports.native_market_risk import (
    NativeRateFxTradeRisk, render_native_rate_fx_sensitivities,
    render_native_rate_fx_scenarios,
)
from ingot.sensitivity.types import UnsupportedSensitivityError


def build_capfloor_raw_sensitivity(source: Path) -> tuple[str, int]:
    """Return native-format raw rows for aligned, non-par cap/floor scope only."""
    entrypoint = Path(source).resolve()
    root = ET.parse(entrypoint).getroot()
    node = next((row for row in root.findall("./Analytics/Analytic")
                 if row.get("type") == "sensitivity"
                 and (row.findtext("./Parameter[@name='active']") or "").strip().casefold()
                 in {"y", "true", "1"}), None)
    if node is None:
        raise UnsupportedSensitivityError("aligned cap/floor report requires active sensitivity")
    controls = _parameters(node, "sensitivity")
    if controls.get("alignPillars", "N").strip().casefold() not in {"y", "yes", "1", "true"}:
        raise UnsupportedSensitivityError("cap/floor raw report requires alignPillars=Y")
    if controls.get("parSensitivity", "N").strip().casefold() in {"y", "yes", "1", "true"}:
        raise UnsupportedSensitivityError("cap/floor raw report does not support par sensitivity")
    if controls.get("outputJacobi", "N").strip().casefold() in {"y", "yes", "1", "true"}:
        jacobi = read_ore_report_request(root).option_contract("sensitivity", "outputJacobi")
        if jacobi.status is not OreOptionStatus.NATIVE_INERT:
            raise UnsupportedSensitivityError("cap/floor raw report does not support Jacobian output")

    valuation = reprice_market_risk_capfloor(entrypoint)
    scope = valuation.aligned.scope
    if not scope.capfloor_only or not scope.align_pillars or scope.par_sensitivity:
        raise UnsupportedSensitivityError("cap/floor aligned report resolved outside its source-bound scope")
    trades = []
    for trade in valuation.trades:
        factor_keys = {factor.shift.key for factor in trade.repricing.factors}
        overrides = {key: value for key, value in valuation.reported_shift_overrides.items()
                     if key in factor_keys}
        trades.append(NativeRateFxTradeRisk(
            trade.trade_id, trade.trade_currency, trade.base_to_trade,
            trade.repricing, trade.par_delta_pnl, reported_shift_overrides=overrides,
        ))
    content = render_native_rate_fx_sensitivities(
        tuple(trades), scope.request.context.base_currency, scope.threshold, par=False,
    )
    return content, max(0, len(content.splitlines()) - 1)


def build_capfloor_scenario_report(source: Path) -> tuple[str, int]:
    """Render the scenario-only projection closure after native parity checks."""
    valuation = reprice_market_risk_capfloor(Path(source).resolve())
    scope = valuation.aligned.scope
    if not scope.capfloor_only or set(valuation.scenario_repricing) != {
            trade.trade_id for trade in valuation.trades}:
        raise UnsupportedSensitivityError("cap/floor scenario closure is incomplete")
    trades = []
    for trade in valuation.trades:
        result = valuation.scenario_repricing[trade.trade_id]
        factor_keys = {factor.shift.key for factor in result.factors}
        trades.append(NativeRateFxTradeRisk(
            trade.trade_id, trade.trade_currency, trade.base_to_trade, result,
            {factor.shift.key: 0.0 for factor in result.factors},
            reported_shift_overrides={key: value for key, value in
                                      valuation.reported_shift_overrides.items()
                                      if key in factor_keys},
        ))
    content = render_native_rate_fx_scenarios(tuple(trades), scope.threshold)
    return content, max(0, len(content.splitlines()) - 1)


def build_capfloor_market_risk_cli_reports(
    source: Path, root: ET.Element, active_types: tuple[str, ...],
):
    """Compose ordinary cap/floor pricing and the independently verified raw slice."""
    from ingot.adapters.report_inputs.ore_request import read_ore_report_request
    from ingot.adapters.report_inputs.market_risk_capfloor_ordinary import (
        price_market_risk_ordinary_capfloors,
    )
    from ingot.errors import UnsupportedInputError
    from ingot.reports.ore_npv import OreNpvNumberFormat, render_ore_npv_report
    from ingot.reports.publication import report_filename

    ordinary = price_market_risk_ordinary_capfloors(source)
    report_request = read_ore_report_request(root)
    sensitivity_node = next((row for row in root.findall("./Analytics/Analytic")
                             if row.get("type") == "sensitivity"
                             and (row.findtext("./Parameter[@name='active']") or "").strip().casefold()
                             in {"y", "true", "1"}), None)
    controls = _parameters(sensitivity_node, "sensitivity") if sensitivity_node is not None else {}
    output_owners: dict[str, set[str]] = {}
    for node in root.findall("./Analytics/Analytic"):
        if (node.findtext("./Parameter[@name='active']") or "").strip().casefold() not in {"y", "true", "1"}:
            continue
        owner = (node.get("type") or "").strip()
        for parameter in node.findall("./Parameter"):
            name = parameter.get("name") or ""
            if name == "outputFileName" or name.endswith("OutputFile"):
                output_owners.setdefault((parameter.text or "").strip().casefold(), set()).add(owner)

    files: dict[str, str] = {}
    artifacts: list[dict[str, object]] = []
    raw_name = controls.get("sensitivityOutputFile", "sensitivity.csv")
    scenario_name = controls.get("scenarioOutputFile", "scenario.csv")
    inventory_name = "sensitivity_config.csv"
    raw_content = None
    raw_count = 0
    scenario_content = None
    scenario_count = 0
    inventory_content = None
    inventory_count = 0
    inventory_blocker = (
        "configured factor inventory could not be bound to the selected sensitivity market")
    blocker = ("ordinary cap/floor pricing market uses the selected pricing role; "
               "simulation sensitivity remains deferred on this route")
    try:
        if sensitivity_node is None:
            raise UnsupportedSensitivityError("aligned raw cap/floor report requires active sensitivity")
        raw_content, raw_count = build_capfloor_raw_sensitivity(source)
        scenario_content, scenario_count = build_capfloor_scenario_report(source)
    except (UnsupportedInputError, UnsupportedSensitivityError, ValueError, OSError, ET.ParseError) as exc:
        blocker = f"aligned raw cap/floor scope is unavailable: {exc}"
    try:
        from ingot.adapters.report_inputs.market_risk_configured_inventory import (
            render_configured_factor_inventory,
        )
        inventory_content = render_configured_factor_inventory(
            source, require_selected_sources=True)
        inventory_count = max(0, len(inventory_content.splitlines()) - 1)
    except (UnsupportedInputError, UnsupportedSensitivityError, ValueError, OSError, ET.ParseError) as exc:
        inventory_blocker = f"configured factor inventory is deferred: {exc}"

    raw_reason = "aligned raw cap/floor rows and scenario values are verified; other sensitivity products remain deferred"
    if raw_content is not None:
        planned = (raw_name, scenario_name, inventory_name)
        if (any(not report_filename(name) for name in planned)
                or len({name.casefold() for name in planned}) != len(planned)
                or any(output_owners.get(name.casefold(), set()) - {"sensitivity"} for name in planned)):
            raise ValueError("aligned cap/floor report destinations are unsafe or colliding")

    for analytic in active_types:
        if analytic in {"npv", "cashflow"} and analytic in report_request.active_by_name:
            default_name = "npv.csv" if analytic == "npv" else "flows.csv"
            filename = report_request.by_name[analytic].output_file(default_name)
            if (not report_filename(filename) or output_owners.get(filename.casefold(), set()) - {analytic}
                    or filename.casefold() in {name.casefold() for name in files}):
                raise ValueError("ordinary cap/floor report destinations are unsafe or colliding")
            if analytic == "npv":
                content = render_ore_npv_report(
                    ordinary.npv_rows, number_format=OreNpvNumberFormat.SOURCE_FIXED)
                files[filename] = content
                artifacts.extend((
                    {"name": f"analytic:{analytic}", "analytic": analytic, "requested": True,
                     "status": "COMPLETE", "output_files": (filename,),
                     "row_count": len(ordinary.npv_rows), "blockers": ()},
                    {"name": f"analytic_output:{analytic}/{filename}", "analytic": analytic,
                     "requested": True, "status": "COMPLETE", "output_files": (filename,),
                     "row_count": len(ordinary.npv_rows), "blockers": ()},
                ))
            else:
                flow_blocker = ("ordinary cap/floor cashflows are deferred: optionlet coupon/PV rows "
                                "have not passed the existing native report tolerance gate")
                artifacts.extend((
                    {"name": f"analytic:{analytic}", "analytic": analytic, "requested": True,
                     "status": "DEFERRED", "output_files": (), "row_count": None,
                     "blockers": (flow_blocker,)},
                    {"name": f"analytic_output:{analytic}/{filename}", "analytic": analytic,
                     "requested": True, "status": "DEFERRED", "output_files": (),
                     "row_count": None, "blockers": (flow_blocker,)},
                ))
        elif analytic == "sensitivity" and raw_content is not None:
            if raw_name.casefold() in {name.casefold() for name in files}:
                raise ValueError("aligned cap/floor report destinations are unsafe or colliding")
            files[raw_name] = raw_content
            artifacts.extend((
                {"name": "analytic:sensitivity", "analytic": analytic, "requested": True,
                 "status": "PARTIAL", "output_files": (), "row_count": None,
                 "blockers": (raw_reason,)},
                {"name": f"analytic_output:sensitivity/{raw_name}", "analytic": analytic,
                 "requested": True, "status": "PARTIAL", "output_files": (raw_name,),
                 "row_count": raw_count, "blockers": (raw_reason,)},
                {"name": f"analytic_output:sensitivity/{scenario_name}", "analytic": analytic,
                 "requested": True,
                 "status": "COMPLETE" if scenario_content is not None else "DEFERRED",
                 "output_files": (scenario_name,) if scenario_content is not None else (),
                 "row_count": scenario_count if scenario_content is not None else None,
                 "blockers": () if scenario_content is not None else
                 ("scenario-only cap/floor valuation failed parity prerequisites",)},
            ))
            if scenario_content is not None:
                if scenario_name.casefold() in {name.casefold() for name in files}:
                    raise ValueError("aligned cap/floor scenario destination is unsafe or colliding")
                files[scenario_name] = scenario_content
            if inventory_content is not None:
                if inventory_name.casefold() in {name.casefold() for name in files}:
                    raise ValueError("aligned cap/floor report destinations are unsafe or colliding")
                files[inventory_name] = inventory_content
                artifacts.append({"name": f"analytic_output:sensitivity/{inventory_name}",
                                  "analytic": analytic, "requested": True,
                                  "status": "COMPLETE", "output_files": (inventory_name,),
                                  "row_count": inventory_count, "blockers": ()})
            else:
                artifacts.append({"name": f"analytic_output:sensitivity/{inventory_name}",
                                  "analytic": analytic, "requested": True,
                                  "status": "DEFERRED", "output_files": (),
                                  "row_count": None, "blockers": (inventory_blocker,)})
        else:
            artifacts.append({"name": f"analytic:{analytic}", "analytic": analytic,
                              "requested": True, "status": "DEFERRED", "output_files": (),
                              "row_count": None, "blockers": (blocker,)})
            node = next(row for row in root.findall("./Analytics/Analytic")
                        if (row.get("type") or "").strip() == analytic)
            for parameter in node.findall("./Parameter"):
                if parameter.get("name") == "outputFileName" or (parameter.get("name") or "").endswith("OutputFile"):
                    filename = (parameter.text or "").strip()
                    artifacts.append({"name": f"analytic_output:{analytic}/{filename}",
                                      "analytic": analytic, "requested": True,
                                      "status": "DEFERRED", "output_files": (),
                                      "row_count": None, "blockers": (blocker,)})
    return (files, active_types, False,
            "ordinary cap/floor pricing plus partial aligned raw sensitivity when source-backed",
            tuple(artifacts))
