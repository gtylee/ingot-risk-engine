"""Assemble typed MarketRisk sensitivity rows and scope coverage."""
from __future__ import annotations

from pathlib import Path

from ingot.adapters.risk_inputs.market_risk_scope import MarketRiskNodeValuation
from ingot.reports.market_risk_sensitivity import (
    MarketRiskSensitivityCoverageRow, MarketRiskSensitivityReport,
)
from ingot.reports.ore_sensitivity import build_ore_sensitivity_report


def build_market_risk_sensitivity_report(
    valuation: MarketRiskNodeValuation,
) -> MarketRiskSensitivityReport:
    """Bind node repricing to the single selected trade and retain omitted scope."""
    if not isinstance(valuation, MarketRiskNodeValuation):
        raise TypeError("source-bound MarketRisk node valuation is required")
    scope = valuation.scope
    result = valuation.pricing.result
    if (len(scope.selected_trade_ids) != 1
            or tuple(scope.selected_trade_ids) != tuple(valuation.pricing.trade_ids)):
        raise ValueError("trade-level MarketRisk sensitivity output requires one matching selected trade")
    shifts = {factor.shift.key: factor.shift.size for factor in result.factors}
    sensitivity = build_ore_sensitivity_report(
        result, valuation.pricing.currency, trade_id=scope.selected_trade_ids[0],
        shift_size_overrides=shifts)
    sensitivity_output = dict(scope.deferred_controls).get("sensitivityOutputFile")
    if not sensitivity_output:
        raise ValueError("selected MarketRisk sensitivity output filename is not configured")
    output_path = Path(sensitivity_output)
    if output_path.is_absolute() or ".." in output_path.parts or output_path.suffix.casefold() != ".csv":
        raise ValueError("selected MarketRisk sensitivity output path is unsafe")
    coverage_output = output_path.with_name(f"{output_path.stem}_coverage{output_path.suffix}").as_posix()

    coverage = []
    coverage.append(MarketRiskSensitivityCoverageRow(
        "trade", scope.selected_trade_ids[0], "computed",
        f"published {len(result.factors)} single-factor and {len(result.crosses)} cross-gamma rows"))
    for trade_id in scope.excluded_trade_ids:
        coverage.append(MarketRiskSensitivityCoverageRow(
            "trade", trade_id, "unsupported",
            "outside the selected source-bound FX-forward pricing scope"))

    supported_families = {
        "DiscountCurves" if shift.key.kind == "DISCOUNT_CURVE" else
        "FxSpots" if shift.key.kind == "FX_SPOT" else shift.key.kind
        for shift in scope.sensitivity.shifts
    }
    for family in scope.configured_risk_families:
        status = "partial" if family in supported_families else "deferred"
        coverage.append(MarketRiskSensitivityCoverageRow(
            "risk_family", family, status,
            "selected factors are repriced; omitted factors remain listed below"
            if status == "partial" else "not represented by this pricing scope"))
    for item in scope.excluded_risk_factors:
        coverage.append(MarketRiskSensitivityCoverageRow(
            "risk_factor_or_control", item, "deferred",
            "configured source item is not part of the selected repricing slice"))

    for name, value in scope.deferred_controls:
        status = "partial" if name == "sensitivityOutputFile" and value == sensitivity_output else "deferred"
        detail = ("selected supported sensitivity rows are emitted to this file"
                  if status == "partial" else f"source value: {value}")
        coverage.append(MarketRiskSensitivityCoverageRow(
            "sensitivity_control", name, status, detail))
    for analytic, output in scope.deferred_analytic_outputs:
        status = "partial" if analytic == "sensitivity" and output == sensitivity_output else "deferred"
        detail = ("contains only the selected trade and supported non-par risk rows"
                  if status == "partial" else "active source report is not produced by this slice")
        coverage.append(MarketRiskSensitivityCoverageRow(
            "analytic_output", f"{analytic}/{output}", status, detail))
    for analytic in scope.active_analytics:
        status = "partial" if analytic == "sensitivity" else "deferred"
        coverage.append(MarketRiskSensitivityCoverageRow(
            "analytic", analytic, status,
            "supported selected-trade node sensitivities only"
            if status == "partial" else "active analytic output is not produced"))

    coverage.append(MarketRiskSensitivityCoverageRow(
        "sensitivity_control", "ComputeGamma", "applied",
        f"single-factor gamma computed: {scope.sensitivity.compute_gamma}"))
    coverage.append(MarketRiskSensitivityCoverageRow(
        "sensitivity_control", "CrossGammaFilter", "partial",
        f"{len(scope.sensitivity.cross_pairs)} selected configured factor pairs computed"))
    return MarketRiskSensitivityReport(
        sensitivity, tuple(coverage), output_path.as_posix(), coverage_output)


__all__ = ["build_market_risk_sensitivity_report"]
