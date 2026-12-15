"""Bind native-format reports and explicit coverage to selected rates/FX risk."""
from __future__ import annotations

from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from ingot.adapters.risk_inputs.ore_market_risk_rates_fx import MarketRiskRatesFxValuation
from ingot.adapters.risk_inputs.market_risk_rates_fx_inventory import build_market_risk_rates_fx_inventory
from ingot.reports.native_market_risk import (
    NativeRateFxTradeRisk, render_native_rate_fx_par_reports, render_native_rate_fx_scenarios,
    render_native_rate_fx_sensitivities, render_native_risk_factor_states, NativeRiskFactorState,
)
from ingot.reports.schema import csv_report


def build_market_risk_rates_fx_reports(valuation: MarketRiskRatesFxValuation) -> Mapping[str, str]:
    """Return a partial, source-named native report bundle with coverage ledger.

    No filesystem publication or CLI registration is performed here. The caller
    owns publication with the ordinary report generation manifest.
    """
    scope = valuation.scope
    controls = dict(scope.sensitivity_controls)
    files: dict[str, str] = {}
    reserved = {Path(output).as_posix().casefold() for kind, output in scope.active_outputs
                if kind != "sensitivity"}

    def add(path: str, content: str):
        output = Path(path)
        if (not path or output.is_absolute() or ".." in output.parts
                or output.suffix.casefold() != ".csv"
                or output.as_posix().casefold() in reserved | {k.casefold() for k in files}):
            raise ValueError(f"unsafe or duplicate risk output: {path!r}")
        files[output.as_posix()] = content

    trades = tuple(NativeRateFxTradeRisk(t.trade_id, t.trade_currency, t.base_to_trade,
                                         t.repricing, t.par_delta_pnl) for t in valuation.trades)
    if not trades:
        raise ValueError("no computed trade-level risk to report")
    ccy = scope.request.context.base_currency
    output_precision = int(controls.get("outputPrecision", "0"))
    sensitivity_file = controls.get("sensitivityOutputFile", "sensitivity.csv")
    add(sensitivity_file, render_native_rate_fx_sensitivities(
        trades, ccy, scope.threshold, par=False, output_precision=output_precision))
    add(controls.get("parSensitivityOutputFile", "parsensitivity.csv"),
        render_native_rate_fx_sensitivities(
            trades, ccy, scope.threshold, par=True, output_precision=output_precision))
    add(controls.get("scenarioOutputFile", "scenario.csv"),
        render_native_rate_fx_scenarios(trades, scope.threshold))
    inventory = build_market_risk_rates_fx_inventory(
        scope.entrypoint, trade_ids=scope.selected_trade_ids)
    inventory_states = tuple(NativeRiskFactorState(
        entry.shift, entry.base_value, entry.shift_size, entry.base_value, entry.shift_size)
        for entry in inventory.entries)
    add("sensitivity_config.csv", render_native_risk_factor_states(inventory_states))
    matrices = controls.get("outputJacobi", "N").strip().casefold() in {"y", "true", "1"}
    for name, content in render_native_rate_fx_par_reports(
            valuation.jacobian, valuation.par_rates, scope.sensitivity.shifts,
            include_matrices=matrices).items():
        path = {"jacobi": "jacobiOutputFile", "jacobi_inverse": "jacobiInverseOutputFile"}.get(name)
        add(controls.get(path, name + ".csv"), content)
    coverage = [("trade", trade.trade_id, "computed", "raw nodes, configured cross-gamma and par deltas")
                for trade in trades]
    coverage.extend(("trade", trade_id, "unsupported", reason)
                    for trade_id, reason in scope.excluded_trades)
    coverage.extend(("risk_factor_or_control", item, "deferred", "outside selected rates/FX risk closure")
                    for item in scope.excluded_risk_factors)
    coverage.extend(("analytic_output", f"{analytic}/{output}",
                     "partial" if output in files else "deferred",
                     "selected rates/FX report rows only" if output in files else "not produced by this slice")
                    for analytic, output in scope.active_outputs)
    coverage.append(("sensitivity_control", "parSensitivity", "applied",
                     f"{len(valuation.jacobian.par_keys)} source rate instruments; FX spot passes through"))
    coverage.append(("sensitivity_control", "alignPillars", "applied", str(scope.align_pillars)))
    coverage.append(("sensitivity_control", "CrossGammaFilter", "partial",
                     f"{len(scope.sensitivity.cross_pairs)} source selected cross-gamma pairs"))
    coverage.append(("sensitivity_control", "ComputeGamma", "applied",
                     str(scope.sensitivity.compute_gamma)))
    coverage.append(("sensitivity_output", "sensitivity_config.csv", "partial",
                     f"{len(inventory_states)} source-built rates/FX rows; other configured families remain deferred"
                     + (f"; absent simulation axes omitted: {', '.join(inventory.omitted_factors)}"
                        if inventory.omitted_factors else "")))
    for control in ("recalibrateModels", "optimiseRiskFactors"):
        if control in controls:
            coverage.append(("sensitivity_control", control, "partial",
                             "source dependency closure, deterministic pricing only"
                             if control == "optimiseRiskFactors" else
                             "no calibrated pricing models in selected linear scope"))

    path = Path(sensitivity_file)
    add(path.with_name(f"{path.stem}_coverage{path.suffix}").as_posix(),
        csv_report(("Category", "Identifier", "Status", "Detail"), coverage))
    return MappingProxyType(files)
