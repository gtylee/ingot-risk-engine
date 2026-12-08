"""Ordinary raw-file publication of the bounded original CCS report route."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import QuantLib as ql

from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.scenario_inputs.exposure_swap_portfolio import compile_exposure_swap_portfolio
from ingot.adapters.report_inputs.exposure_local_swap_reports import price_local_exposure_swaps
from ingot.reports.additional_result_serialization import render_native_additional_results
from ingot.reports.ore_cashflow import OreCashflowNumberFormat, render_ore_cashflow_report
from ingot.adapters.report_inputs.exposure_ccs_report import (
    build_original_exposure_ccs_reports,
)
from ingot.adapters.report_inputs.exposure_lgm_simulation_reports import render_lgm_simulation_artifacts
from ingot.adapters.report_inputs.exposure_ccs_xva import build_original_exposure_ccs_xva
from ingot.adapters.report_inputs.exposure_ccs_xva_reports import render_original_exposure_ccs_native_reports
from ingot.adapters.report_inputs.exposure_ccs_xva_source import build_selected_ccs_credit
from ingot.adapters.report_inputs.original_curves import (
    inspect_original_curves_report, render_original_curve_diagnostics,
)
from ingot.exposure.kernels import CreditInputs, NettingAssignments
from ingot.reports.ore_cube import render_ore_cube_reports
from ingot.adapters.report_inputs.inactive_csa_side_source import build_source_inactive_csa_side_reports
from ingot.reports.ore_npv import OreNpvNumberFormat, OreNpvReportRow, render_ore_npv_report


@dataclass(frozen=True, slots=True)
class CcsCliManifest:
    requested_analytics: tuple[str, ...]
    reports: Mapping[str, str | bytes]
    artifacts: tuple[Mapping[str, object], ...]
    requested_artifacts_complete: bool
    scope: str = "original source-bound inactive-CSA swap portfolio deterministic, simulation and CVA reports"


def _npv_rows(assembly, book, diagnostic):
    base = assembly.report_request.base_currency
    asof = assembly.asof
    dc = ql.ActualActual(ql.ActualActual.ISDA)
    rows = []
    for contract in book.contracts:
        # ORE Swap::build takes NPV and notional currency from the first
        # source leg with a notional; its current coupon sets the notional.
        legs = sorted({coupon.leg_no for coupon in contract.coupons})
        candidates = [coupon for coupon in contract.coupons if coupon.leg_no == legs[0]]
        if not candidates or any(coupon.fixed_notional is None for coupon in candidates):
            raise ValueError("first notional-source leg must have explicit fixed notionals")
        first = min(candidates, key=lambda coupon: coupon.accrual_start)
        current = [coupon for coupon in candidates if coupon.accrual_start <= asof < coupon.accrual_end]
        if len(current) > 1:
            raise ValueError("overlapping current notional intervals")
        notional = current[0].fixed_notional if current else (
            first.fixed_notional if asof < first.accrual_start else 0.0)
        currency = first.currency
        fx_values = {flow.fx_local_to_eur for flow in diagnostic.flows
                     if flow.trade_id == contract.trade_id and flow.currency == currency}
        if len(fx_values) != 1 or min(fx_values) <= 0:
            raise ValueError("first-leg NPV currency has no unique source FX conversion")
        fx = next(iter(fx_values))
        maturity = max(flow.payment_date for flow in (*contract.coupons, *contract.principal_events))
        npv_base = diagnostic.npv_eur[contract.trade_id]
        rows.append(OreNpvReportRow(
            contract.trade_id, "Swap", maturity,
            dc.yearFraction(ql.Date.from_date(asof), ql.Date.from_date(maturity)),
            npv_base / fx, currency, npv_base, base, float(notional), currency,
            float(notional) * fx, contract.netting_set, contract.counterparty,
        ))
    return tuple(rows)


def _artifact(name, analytic, files, *, status="COMPLETE", blockers=(), requested=True):
    return MappingProxyType({"name": name, "analytic": analytic, "requested": requested,
                             "status": status, "output_files": tuple(files),
                             "row_count": None, "blockers": tuple(blockers)})


def _safe_filename(value: str | None, fallback: str) -> str:
    value = value or fallback
    path = Path(value)
    if value in {".", ".."} or path.is_absolute() or path.name != value:
        raise ValueError(f"unsafe configured CCS report filename {value!r}")
    return value


def build_original_exposure_ccs_cli_manifest(source: Path) -> CcsCliManifest:
    """Compute supported raw outputs once; never read existing native reports."""
    assembly = assemble_exposure_market(Path(source))
    active = assembly.report_request.active_by_name
    reports: dict[str, str | bytes] = {}
    artifacts: list[Mapping[str, object]] = []

    def publish(name: str, analytic: str, content: Mapping[str, str | bytes]):
        if any(key.casefold() in {filename.casefold() for filename in reports} for key in content):
            raise ValueError("configured CCS report outputs collide")
        reports.update(content)
        artifacts.append(_artifact(name, analytic, content))

    def block(name, analytic, files, reason):
        artifacts.append(_artifact(name, analytic, files, status="UNSUPPORTED", blockers=(reason,)))

    book = compile_exposure_swap_portfolio(assembly)
    population = build_original_exposure_ccs_reports(source, market=assembly, book=book.cross_currency)
    local = price_local_exposure_swaps(assembly, book.ordinary)
    npvs = (*_npv_rows(assembly, book.cross_currency, population.diagnostic), *local.npv)
    if {row.trade_id for row in npvs} != set(book.trade_ids):
        raise ValueError("ordinary swap pricing did not resolve every portfolio trade")
    ordinary = {**population.diagnostic.npv_eur, **{row.trade_id: row.npv_base for row in local.npv}}
    npv_name = active["npv"].output_file("npv.csv")
    publish("npv", "npv", {npv_name: render_ore_npv_report(
        sorted(npvs, key=lambda row: row.trade_id), number_format=OreNpvNumberFormat.SOURCE_FIXED)})
    publish("additional_results", "npv", {"additional_results.csv": render_native_additional_results(
        (*population.additional_results, *local.additional_results), precision=population.additional_results_precision)})
    publish("cashflows", "cashflow", {active["cashflow"].output_file("flows.csv"):
        render_ore_cashflow_report(sorted((*population.cashflows, *local.cashflows),
            key=lambda row: (row.trade_id, row.leg_no, row.cashflow_no)),
            number_format=OreCashflowNumberFormat.SOURCE_FIXED)})

    if "curves" in active:
        coverage = inspect_original_curves_report(assembly)
        if coverage.complete_curves_csv_available:
            from ingot.reports.curves import render_curves_csv
            publish("curves", "curves", {active["curves"].output_file("curves.csv"):
                                            render_curves_csv(coverage.report_values)})
        else:
            block("curves", "curves", (active["curves"].output_file("curves.csv"),),
                  "; ".join(coverage.blockers))
            diagnostics = render_original_curve_diagnostics(coverage)
            if diagnostics:
                publish("curves_supported_subset_and_coverage", "curves", diagnostics)
        if coverage.request.output_todays_market_calibration:
            block("todaysmarketcalibration", "curves",
                  ("todaysmarketcalibration.csv", "todaysmarketcalibration_cashflows.csv"),
                  coverage.market_calibration_blocker)

    if "simulation" in active and "xva" in active:
        sim, xva = active["simulation"], active["xva"]
        cube_name = _safe_filename(sim.parameter("cubeFile"), "cube.csv.gz")
        scenario_name = _safe_filename(sim.parameter("aggregationScenarioDataFileName"), "scenariodata.csv.gz")
        raw_name = _safe_filename(xva.parameter("rawCubeOutputFile"), "rawcube.csv")
        net_name = _safe_filename(xva.parameter("netCubeOutputFile"), "netcube.csv")
        if (xva.parameter("cubeFile") != cube_name or xva.parameter("scenarioFile") != scenario_name):
            raise ValueError("CCS simulation and XVA cube or aggregation filenames differ")
        try:
            run = build_original_exposure_ccs_xva(source, market=assembly)
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            block("simulation", "simulation", (cube_name, scenario_name), str(exc))
            block("xva", "xva", (raw_name, net_name, "xva.csv"), str(exc))
        else:
            if dict(run.ordinary_pricing_t0_npv_eur) != ordinary:
                raise ValueError("ordinary and scenario pricing source assembly differed")
            try:
                cube_text, scenario_text = render_lgm_simulation_artifacts(
                    run.market_run.generated_paths, run.market_run.pricing_market,
                    run.discounted_cube, assembly)
            except (ValueError, RuntimeError, ArithmeticError) as exc:
                block("simulation", "simulation", (cube_name, scenario_name), str(exc))
            else:
                publish("scenario_cube", "simulation", {cube_name: cube_text})
                publish("aggregation_scenario_data", "simulation", {scenario_name: scenario_text})

            names = (run.closeout.counterparty_obligor, run.closeout.own_obligor)
            survival, recoveries, refs, provenance = build_selected_ccs_credit(
                assembly, names, run.discounted_cube.dates)
            if provenance != run.credit_provenance:
                raise ValueError("selected credit data differs from the computed CCS exposure run")
            cp, own = (refs[name] for name in names)
            credit = CreditInputs(run.discounted_cube.dates, survival[cp], survival[own],
                                  recoveries[cp], recoveries[own], run.discounted_cube.clock_id, provenance)
            assignments = NettingAssignments(run.discounted_cube.trade_ids,
                                             tuple(book.bindings[trade][1] for trade in run.discounted_cube.trade_ids))
            raw_text, net_text = render_ore_cube_reports(run.discounted_cube, assignments)
            publish("raw_npv_cube", "xva", {raw_name: raw_text})
            publish("netting_cube", "xva", {net_name: net_text})
            publish("cva_and_exposure", "xva", render_original_exposure_ccs_native_reports(run, credit))
            try:
                side = build_source_inactive_csa_side_reports(
                    assembly, netting_sets=(run.netting_set,), dates=run.discounted_cube.dates,
                    expected_netting_sha256=dict(run.source_sha256)["nettingFile"])
            except (ValueError, RuntimeError, ArithmeticError) as exc:
                block("inactive_side_reports", "xva",
                      (f"cva_sensitivity_nettingset_{run.netting_set}.csv",
                       f"colva_nettingset_{run.netting_set}.csv"), str(exc))
            else:
                publish("inactive_cva_sensitivity_and_colva", "xva", side)
            artifacts.append(_artifact("DVA", "xva", (), status="NOT_REQUESTED", requested=False,
                                       blockers=("CVA-only source; DVA diagnostic is not published as an adjustment",)))
    else:
        for name in set(active).intersection({"simulation", "xva"}):
            block(name, name, (), "CCS original path route requires both simulation and XVA")

    for kind in set(active) - {"npv", "cashflow", "curves", "simulation", "xva"}:
        block(kind, kind, (), "analytic is outside the verified original CCS route")
    assembly.assert_sources_unchanged()
    complete = all(row["status"] == "COMPLETE" for row in artifacts if row["requested"])
    return CcsCliManifest(tuple(active), MappingProxyType(reports), tuple(artifacts), complete)
