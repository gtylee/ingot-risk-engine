"""Native-format combined MarketRisk report bundle with per-source coverage."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from ingot.adapters.risk_inputs.ore_market_risk_combined import CombinedMarketRiskValuation
from ingot.adapters.risk_inputs.market_risk_rates_fx_inventory import build_market_risk_rates_fx_inventory
from ingot.adapters.risk_inputs.market_risk_inflation_inventory import build_configured_inflation_inventory
from ingot.adapters.risk_inputs.market_risk_equity_spot_inventory import (
    build_configured_equity_spot_inventory,
)
from ingot.adapters.risk_inputs.market_risk_credit_inventory import build_configured_credit_inventory
from ingot.adapters.risk_inputs.market_risk_optionlet_inventory import build_configured_optionlet_inventory
from ingot.adapters.risk_inputs.market_risk_fx_vol_inventory import build_configured_fx_vol_inventory
from ingot.adapters.risk_inputs.market_risk_security_spread_inventory import (
    build_configured_security_spread_inventory,
)
from ingot.adapters.risk_inputs.market_risk_credit_vol_inventory import (
    build_configured_cds_vol_inventory, build_configured_base_correlation_inventory,
)
from ingot.reports.market_risk_sensitivity import MarketRiskSensitivityCoverageRow
from ingot.reports.native_market_risk import (
    NativeRateFxTradeRisk, NativeRiskFactorState, native_risk_factor_label,
    render_native_rate_fx_par_reports, render_native_rate_fx_scenarios,
    render_native_rate_fx_sensitivities, render_native_risk_factor_states,
)
from ingot.reports.publication import report_filename
from ingot.reports.schema import csv_report


@dataclass(frozen=True, slots=True)
class CombinedMarketRiskReports:
    files: Mapping[str, str]
    coverage: tuple[MarketRiskSensitivityCoverageRow, ...]
    source_sha256: Mapping[str, str]
    active_analytics: tuple[str, ...]
    complete: bool
    scope_description: str

    @property
    def artifacts(self) -> tuple[Mapping[str, object], ...]:
        """Directly compatible with the normal CLI generation manifest."""
        return tuple({
            "name": f"{row.category}:{row.identifier}",
            "analytic": row.category,
            "requested": True,
            "status": row.status.upper(),
            "output_files": (),
            "row_count": None,
            "blockers": (row.detail,) if row.status in {"partial", "deferred", "unsupported"} else (),
        } for row in self.coverage if row.category != "trade_factor")


_FAMILY_LABELS = {
    "DiscountCurves": "DiscountCurve", "IndexCurves": "IndexCurve", "FxSpots": "FXSpot",
    "FxVolatilities": "FXVolatility", "SwaptionVolatilities": "SwaptionVolatility",
    "CapFloorVolatilities": "OptionletVolatility", "EquitySpots": "EquitySpot",
    "EquityVolatilities": "EquityVolatility", "CreditCurves": "SurvivalProbability",
    "ZeroInflationIndexCurves": "ZeroInflationCurve", "YYInflationIndexCurves": "YoYInflationCurve",
}


def build_combined_market_risk_reports(valuation: CombinedMarketRiskValuation) -> CombinedMarketRiskReports:
    """Serialize only the source-verified scopes; leave other requested reports deferred."""
    controls = dict(valuation.source_controls)
    files: dict[str, str] = {}
    reserved = {name.casefold() for kind, name in valuation.active_outputs if kind != "sensitivity"}
    def add(name, content):
        if (not report_filename(name) or name.casefold() in reserved | {k.casefold() for k in files}):
            raise ValueError(f"unsafe or conflicting combined risk report filename {name!r}")
        files[name] = content

    native_trades = []
    for trade in valuation.trades:
        keys = ({f.shift.key for f in trade.repricing.factors} |
                {s.key for s in trade.par_shifts})
        overrides = {key: valuation.axes[key].reported_shift for key in keys
                     if valuation.axes[key].reported_shift != valuation.axes[key].actual_shift}
        native_trades.append(NativeRateFxTradeRisk(
            trade.trade_id, trade.currency, trade.base_to_trade, trade.repricing, trade.par_deltas,
            reported_shift_overrides=overrides, par_shifts=trade.par_shifts))
    native_trades = tuple(native_trades)
    if not native_trades:
        raise ValueError("combined risk reports require actual computed trades")
    ccy, threshold = valuation.currency, valuation.threshold
    precision = int(controls.get("outputPrecision", "0"))
    sensitivity = controls.get("sensitivityOutputFile", "sensitivity.csv")
    add(sensitivity, render_native_rate_fx_sensitivities(
        native_trades, ccy, threshold, par=False, output_precision=precision))
    add(controls.get("parSensitivityOutputFile", "parsensitivity.csv"),
        render_native_rate_fx_sensitivities(native_trades, ccy, threshold, par=True,
                                            output_precision=precision))
    add(controls.get("scenarioOutputFile", "scenario.csv"),
        render_native_rate_fx_scenarios(native_trades, threshold))
    inventory_trade_ids = tuple(trade.trade_id for trade in valuation.trades
                                if trade.scope == "rates_fx_linear")
    inventory = build_market_risk_rates_fx_inventory(
        valuation.entrypoint, trade_ids=inventory_trade_ids)
    inflation_inventory = (build_configured_inflation_inventory(valuation.entrypoint)
                           if any(trade.scope == "inflation_swap" for trade in valuation.trades)
                           else None)
    equity_spot_inventory = (build_configured_equity_spot_inventory(valuation.entrypoint)
                             if any(trade.scope == "equity_option" for trade in valuation.trades)
                             else None)
    credit_inventory = (build_configured_credit_inventory(valuation.entrypoint)
                        if any(trade.scope == "cds" for trade in valuation.trades)
                        else None)
    optionlet_inventory = (build_configured_optionlet_inventory(valuation.entrypoint)
                           if any(trade.scope == "capfloor" for trade in valuation.trades)
                           else ())
    fx_vol_inventory = (build_configured_fx_vol_inventory(
        valuation.entrypoint, trade_ids=inventory_trade_ids)
        if inventory_trade_ids else None)
    security_spread_inventory = (build_configured_security_spread_inventory(
        valuation.entrypoint, trade_ids=inventory_trade_ids)
        if inventory_trade_ids else None)
    cds_vol_inventory = (build_configured_cds_vol_inventory(
        valuation.entrypoint, trade_ids=inventory_trade_ids) if inventory_trade_ids else None)
    base_correlation_inventory = (build_configured_base_correlation_inventory(
        valuation.entrypoint, trade_ids=inventory_trade_ids) if inventory_trade_ids else None)
    inventory_states = tuple(NativeRiskFactorState(
        entry.shift, entry.base_value, entry.shift_size, entry.base_value, entry.shift_size)
        for entry in inventory.entries)
    inflation_states = tuple(NativeRiskFactorState(
        entry.shift, entry.base_value, entry.shift_size, entry.base_value, entry.shift_size)
        for entry in inflation_inventory.entries) if inflation_inventory else ()
    new_equity_spots = tuple(entry for entry in equity_spot_inventory.entries
                             if entry.shift.key not in valuation.axes) if equity_spot_inventory else ()
    equity_states = tuple(NativeRiskFactorState(
        entry.shift, entry.base_value, entry.shift_size, entry.base_value, entry.shift_size)
        for entry in new_equity_spots)
    new_credit_nodes = tuple(entry for entry in credit_inventory.entries
                             if entry.shift.key not in valuation.axes) if credit_inventory else ()
    credit_states = tuple(NativeRiskFactorState(
        entry.shift, entry.base_value, entry.shift_size, entry.base_value, entry.shift_size)
        for entry in new_credit_nodes)
    optionlet_states = tuple(NativeRiskFactorState(
        entry.shift, entry.base_value, entry.shift_size, entry.base_value, entry.shift_size,
        reported_factor="na")
        for entry in optionlet_inventory if entry.shift.key not in valuation.axes)
    fx_vol_states = tuple(NativeRiskFactorState(
        entry.shift, entry.base_value, entry.actual_shift,
        entry.reported_base, entry.reported_shift)
        for entry in fx_vol_inventory.entries if entry.shift.key not in valuation.axes) if fx_vol_inventory else ()
    security_spread_states = tuple(NativeRiskFactorState(
        entry.shift, entry.base_value, entry.shift_size, entry.base_value, entry.shift_size)
        for entry in security_spread_inventory.entries
        if entry.shift.key not in valuation.axes) if security_spread_inventory else ()
    cds_vol_states = tuple(NativeRiskFactorState(
        entry.shift, entry.base_value, entry.shift_size, entry.base_value, entry.shift_size)
        for entry in cds_vol_inventory.entries if entry.shift.key not in valuation.axes) if cds_vol_inventory else ()
    base_correlation_states = tuple(NativeRiskFactorState(
        entry.shift, entry.base_value, entry.shift_size, entry.base_value, entry.shift_size)
        for entry in base_correlation_inventory.entries if entry.shift.key not in valuation.axes) if base_correlation_inventory else ()
    inventory_keys = ({entry.shift.key for entry in inventory.entries}
                      | {entry.shift.key for entry in inflation_inventory.entries}
                      if inflation_inventory else {entry.shift.key for entry in inventory.entries})
    other_states = tuple(NativeRiskFactorState(
        row.shift, row.base_value, row.actual_shift, row.reported_base, row.reported_shift)
        for key, row in valuation.axes.items()
        if key.kind not in {"DISCOUNT_CURVE", "INDEX_CURVE", "FX_SPOT",
                            "ZERO_INFLATION_CURVE", "YOY_INFLATION_CURVE"}
        and key not in inventory_keys)
    add("sensitivity_config.csv", render_native_risk_factor_states(
        inventory_states + inflation_states + equity_states + credit_states + optionlet_states
        + fx_vol_states + security_spread_states + cds_vol_states + base_correlation_states + other_states))
    matrix = valuation.par_matrix
    for name, result in render_native_rate_fx_par_reports(
            matrix, matrix.par_rates, matrix.shifts,
            include_matrices=controls.get("outputJacobi", "N").casefold() in {"y", "true", "1"}).items():
        parameter = {"jacobi": "jacobiOutputFile", "jacobi_inverse": "jacobiInverseOutputFile"}.get(name)
        add(controls.get(parameter, name + ".csv"), result)

    coverage = []
    def cover(category, identifier, status, detail):
        coverage.append(MarketRiskSensitivityCoverageRow(category, identifier, status, detail))

    for trade in valuation.trades:
        computed, invariant = set(trade.computed_raw_keys), set(trade.source_invariant_keys)
        par = {shift.key for shift in trade.par_shifts}
        cover("trade", trade.trade_id, "partial" if trade.deferred_dependencies else "computed",
              f"{trade.scope}; {len(computed)} repriced axes, {len(invariant)} proven invariant cross axes, "
              f"{len(par)} par axes")
        for item in trade.deferred_dependencies:
            cover("trade_dependency", trade.trade_id, "deferred", item)
        for key, axis in valuation.axes.items():
            label = native_risk_factor_label(axis.shift)
            identifier = f"{trade.trade_id}/{label}"
            if key in computed:
                cover("trade_factor", identifier, "computed",
                      "repriced; par delta represented" if key in par else "repriced raw risk")
            elif key in invariant:
                cover("trade_factor", identifier, "source_invariant",
                      "source product has no factor dependency; combined scenario equals computed live UP state")
            elif key in par:
                cover("trade_factor", identifier, "par_dependency",
                      "source par Jacobian dependency; raw trade axis omitted")
            else:
                cover("trade_factor", identifier, "deferred", "not evaluated for this scoped trade")
    for trade, reason in valuation.excluded_trades:
        cover("trade", trade, "unsupported", reason)
    for key, row in valuation.axes.items():
        label = native_risk_factor_label(row.shift)
        cover("risk_factor", label, "computed",
              f"source key {row.shift.source_key.value}; scopes {', '.join(row.scopes)}; "
              f"actual base {row.base_value:.15g}; actual shift {row.actual_shift:.15g}" +
              ("; native display sentinel" if row.reported_shift != row.actual_shift else ""))
    for entry in inventory.entries:
        cover("scenario_factor_inventory", native_risk_factor_label(entry.shift), "computed",
              f"source-built configured {entry.shift.key.kind} scenario base {entry.base_value:.15g}; "
              f"absolute shift {entry.shift_size:.15g}; trade-level risk coverage recorded separately")
    if inventory.omitted_factors:
        for factor in inventory.omitted_factors:
            cover("scenario_factor_inventory", factor, "deferred",
                  "configured factor has no selected simulation base axis")
    if inflation_inventory:
        for entry in inflation_inventory.entries:
            cover("scenario_factor_inventory", native_risk_factor_label(entry.shift), "computed",
                  f"source-calibrated configured inflation base {entry.base_value:.15g}; "
                  f"absolute shift {entry.shift_size:.15g}; trade-level risk coverage recorded separately")
        for factor in inflation_inventory.omitted_factors:
            cover("scenario_factor_inventory", factor, "deferred",
                  "configured inflation factor lacks a selected source curve")
    if equity_spot_inventory:
        for entry in new_equity_spots:
            cover("scenario_factor_inventory", native_risk_factor_label(entry.shift), "computed",
                  f"source-selected equity spot base {entry.base_value:.15g}; "
                  f"absolute shift {entry.shift_size:.15g}; trade-level risk coverage recorded separately")
        existing_equity_keys = set(valuation.axes)
        for factor in equity_spot_inventory.omitted_factors:
            name = factor.removeprefix("EquitySpot/")
            if not any(key.kind == "EQUITY_SPOT" and key.qualifier == name for key in existing_equity_keys):
                cover("scenario_factor_inventory", factor, "deferred",
                      "configured equity spot lacks a selected source curve or quote")
    if credit_inventory:
        for entry in new_credit_nodes:
            cover("scenario_factor_inventory", native_risk_factor_label(entry.shift), "computed",
                  f"source-calibrated configured average-hazard base {entry.base_value:.15g}; "
                  f"absolute shift {entry.shift_size:.15g}; trade-level risk coverage recorded separately")
        for factor in credit_inventory.omitted_factors:
            name = factor.removeprefix("SurvivalProbability/")
            if not any(key.kind == "SURVIVAL_PROBABILITY" and key.qualifier == name
                       for key in valuation.axes):
                cover("scenario_factor_inventory", factor, "deferred",
                      "configured survival factor lacks a selected source hazard curve")
    if security_spread_inventory:
        for entry in security_spread_inventory.entries:
            cover("scenario_factor_inventory", native_risk_factor_label(entry.shift), "computed",
                  f"source-selected security quote base {entry.base_value:.15g}; "
                  f"absolute shift {entry.shift_size:.15g}; trade-level risk coverage recorded separately")
        for factor in security_spread_inventory.omitted_factors:
            cover("scenario_factor_inventory", factor, "deferred",
                  "configured security spread lacks a selected simulation security, curve mapping, or quote")
    for family, credit_inventory in (("CDSVolatility", cds_vol_inventory),
                                     ("BaseCorrelation", base_correlation_inventory)):
        if credit_inventory:
            for entry in credit_inventory.entries:
                cover("scenario_factor_inventory", native_risk_factor_label(entry.shift), "computed",
                      f"selected source market base {entry.base_value:.15g}; "
                      f"absolute shift {entry.shift_size:.15g}; trade-level risk coverage recorded separately")
            for factor in credit_inventory.omitted_factors:
                cover("scenario_factor_inventory", factor, "deferred",
                      f"configured {family} factor lacks a matched selected simulation grid or source quote")
    for family, identifier in valuation.configured_factor_entries:
        ore_type = _FAMILY_LABELS.get(family)
        qualifier = identifier.split("=", 1)[-1]
        represented = sum(axis.shift.label.ore_type == ore_type and axis.shift.label.name == qualifier
                          for axis in valuation.axes.values())
        cover("configured_factor_entry", f"{family}/{identifier or 'configured'}",
              "partial" if represented else "deferred",
              f"{represented} selected axes; trade-level coverage recorded separately"
              if represented else "not represented in selected product risk scope")
    for block in matrix.blocks:
        cover("par_block", block.scope, "computed",
              f"{len(block.keys)} explicit axes; {block.dependency_proof}")
    for name, digest in valuation.source_sha256.items():
        cover("source", name, "verified", f"SHA-256 {digest}")
    for analytic, name in valuation.active_outputs:
        cover("analytic_output", f"{analytic}/{name}", "partial" if name in files else "deferred",
              "source-verified selected trade/factor rows only" if name in files else "not produced by combined risk slice")
    for analytic in valuation.active_analytics:
        cover("analytic", analytic, "partial" if analytic == "sensitivity" else "deferred",
              "combined verified sensitivity scope; other product families remain excluded"
              if analytic == "sensitivity" else "active non-risk output not produced")

    path = Path(sensitivity)
    coverage_name = path.with_name(f"{path.stem}_coverage.csv").as_posix()
    add(coverage_name, csv_report(("Category", "Identifier", "Status", "Detail"),
        [(row.category, row.identifier, row.status, row.detail) for row in coverage]))
    scope_name = path.with_name(f"{path.stem}_scope.json").as_posix()
    description = (f"combined source-bound risk covers {len(valuation.trades)}/{len(valuation.source_trades)} "
                   f"trades, {len(valuation.axes)} raw axes and {len(matrix.raw_keys)} par axes")
    add(scope_name, json.dumps({
        "schema": "ingot-market-risk-combined-scope-v1",
        "complete": False,
        "scope": description,
        "source_sha256": dict(valuation.source_sha256),
        "trade_ids": sorted(trade.trade_id for trade in valuation.trades),
        "excluded_trades": dict(valuation.excluded_trades),
        "par_blocks": [{"scope": block.scope, "axis_count": len(block.keys),
                        "dependency_proof": block.dependency_proof} for block in matrix.blocks],
        "files": sorted((*files, scope_name)),
    }, indent=2, sort_keys=True) + "\n")
    return CombinedMarketRiskReports(
        MappingProxyType(files), tuple(coverage), valuation.source_sha256,
        valuation.active_analytics, False, description)
