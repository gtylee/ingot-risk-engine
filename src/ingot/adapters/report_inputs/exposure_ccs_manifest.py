"""Ordinary raw-file publication of the bounded original CCS report route."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from ingot.adapters.ore_run_paths import OreRunPaths

from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.errors import UnsupportedCcsPaymentControlError
from ingot.adapters.ccs_payment_controls import read_ccs_payment_controls
from ingot.adapters.scenario_inputs.exposure_swap_portfolio import compile_exposure_swap_portfolio
from ingot.adapters.report_inputs.exposure_local_swap_reports import price_local_exposure_swaps
from ingot.reports.additional_result_serialization import render_native_additional_results
from ingot.reports.ore_cashflow import OreCashflowNumberFormat, render_ore_cashflow_report
from ingot.adapters.report_inputs.exposure_ccs_report import (
    build_original_exposure_ccs_reports,
)
from ingot.adapters.report_inputs.exposure_lgm_simulation_reports import stream_lgm_simulation_artifacts
from ingot.adapters.report_inputs.exposure_ccs_mpor_producer import stream_ccs_mpor_producer_artifacts
from ingot.adapters.report_inputs.exposure_ccs_actual_date_transport import build_paired_actual_date_run
from ingot.adapters.report_inputs.exposure_ccs_xva import build_original_exposure_ccs_xva
from ingot.adapters.report_inputs.exposure_ccs_xva_reports import (
    render_original_exposure_ccs_native_reports,
)
from ingot.adapters.report_inputs.original_curves import (
    inspect_original_curves_report, render_original_curve_diagnostics,
)
from ingot.reports.ore_cube import stream_ore_cube_reports, stream_ore_net_cube_with_collateral
from ingot.reports.chunks import ReportContent
from ingot.reports.ore_request import xva_exposure_profile_flags
from ingot.adapters.report_inputs.inactive_csa_side_source import build_source_inactive_csa_side_reports
from ingot.reports.ore_npv import OreNpvNumberFormat, render_ore_npv_report
from ingot.adapters.report_inputs.exposure_ccs_partition_ordinary import ccs_npv_rows
from ingot.adapters.report_inputs.exposure_ccs_past_cashflows import (
    asof_principal_report_rows, require_fixed_asof_principal_scope,
)


@dataclass(frozen=True, slots=True)
class CcsCliManifest:
    requested_analytics: tuple[str, ...]
    reports: Mapping[str, ReportContent]
    artifacts: tuple[Mapping[str, object], ...]
    requested_artifacts_complete: bool
    scope: str = "original source-bound inactive-CSA swap portfolio deterministic, simulation and CVA reports"



def _artifact(name, analytic, files, *, status="COMPLETE", blockers=(), requested=True):
    return MappingProxyType({"name": name, "analytic": analytic, "requested": requested,
                             "status": status, "output_files": tuple(files),
                             "row_count": None, "blockers": tuple(blockers)})


def _optional_filename(value: str | None) -> str | None:
    # Native ORE's optional output filenames enable their respective dump;
    # EXPOSURE and XVA in one request share the generated paths in memory.
    if not value:
        return None
    path = Path(value)
    if value in {".", ".."} or path.is_absolute() or path.name != value:
        raise ValueError(f"unsafe configured CCS report filename {value!r}")
    return value


def build_original_exposure_ccs_cli_manifest(source: Path, *,
                                             scenario_backend: str = "numpy",
                                             paths: OreRunPaths | None = None) -> CcsCliManifest:
    """Compute supported raw outputs once; never read existing native reports."""
    assembly = assemble_exposure_market(Path(source), paths=paths)
    payment_controls = read_ccs_payment_controls(assembly.report_request)
    active = assembly.report_request.active_by_name
    reports: dict[str, ReportContent] = {}
    artifacts: list[Mapping[str, object]] = []
    flow_ready = False

    def publish(name: str, analytic: str, content: Mapping[str, ReportContent]):
        if any(key.casefold() in {filename.casefold() for filename in reports} for key in content):
            raise ValueError("configured CCS report outputs collide")
        reports.update(content)
        artifacts.append(_artifact(name, analytic, content))

    def block(name, analytic, files, reason):
        artifacts.append(_artifact(name, analytic, files, status="UNSUPPORTED", blockers=(reason,)))

    def omitted(name, analytic):
        artifacts.append(_artifact(name, analytic, (), status="NOT_REQUESTED", requested=False))

    paired_options = (set(assembly.product_types) == {"CapFloor", "Swap"}
                      and active.get("xva") is not None
                      and active["xva"].parameter("calculationType") == "NoLag")
    if paired_options:
        from ingot.adapters.report_inputs.exposure_heterogeneous_ordinary import (
            build_heterogeneous_ordinary_artifacts,
        )
        ordinary_reports, statuses, _ = build_heterogeneous_ordinary_artifacts(assembly)
        if not all(status["status"] == "COMPLETE" for status in statuses):
            raise ValueError("paired option book requires complete ordinary reports")
        reports.update(ordinary_reports)
        artifacts.extend(statuses)
    else:
        book = compile_exposure_swap_portfolio(assembly)
        ordinary_include = payment_controls.ordinary_include_payment_date
        if ordinary_include:
            require_fixed_asof_principal_scope(assembly, book)
        asof_rows = (asof_principal_report_rows(assembly, book)
                     if payment_controls.cashflow_include_past and not ordinary_include else ())
        population = build_original_exposure_ccs_reports(source, market=assembly, book=book.cross_currency,
                                                           include_asof_principal=ordinary_include)
        local = price_local_exposure_swaps(assembly, book.ordinary)
        npvs = (*ccs_npv_rows(assembly, book.cross_currency, population.diagnostic), *local.npv)
        if {row.trade_id for row in npvs} != set(book.trade_ids):
            raise ValueError("ordinary swap pricing did not resolve every portfolio trade")
        ordinary = {**population.diagnostic.npv_base, **{row.trade_id: row.npv_base for row in local.npv}}
        npv_name = active["npv"].output_file("npv.csv")
        publish("npv", "npv", {npv_name: render_ore_npv_report(
            sorted(npvs, key=lambda row: row.trade_id), number_format=OreNpvNumberFormat.SOURCE_FIXED)})
        if (active["npv"].parameter("additionalResults") or "N").upper() == "Y":
            publish("additional_results", "npv", {"additional_results.csv": render_native_additional_results(
                (*population.additional_results, *local.additional_results), precision=population.additional_results_precision)})
        else:
            omitted("additional_results", "npv")
        if "cashflow" in active:
            publish("cashflows", "cashflow", {active["cashflow"].output_file("flows.csv"):
                render_ore_cashflow_report(sorted((*population.cashflows, *local.cashflows, *asof_rows),
                    key=lambda row: (row.trade_id, row.leg_no, row.cashflow_no)),
                    number_format=OreCashflowNumberFormat.SOURCE_FIXED)})
        else:
            omitted("cashflows", "cashflow")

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
        signed_mpor_requested = (sim.parameter("storeFlows", "N") != "N"
                                 or xva.parameter("mporCashFlowMode", "BothPay") != "BothPay")
        cube_name = _optional_filename(sim.parameter("cubeFile"))
        aggregation_name = _optional_filename(sim.parameter("aggregationScenarioDataFileName"))
        # ORE's XvaAnalytic::writeCube returns both transport cubes when
        # simulation/cubeFile is nonempty. The aggregation filename alone
        # is only an output-name override, not a switch to write a cube.
        scenario_name = (aggregation_name or "scenariodata.csv.gz") if cube_name else None
        raw_name = _optional_filename(xva.parameter("rawCubeOutputFile"))
        net_name = _optional_filename(xva.parameter("netCubeOutputFile"))
        # A configured XVA file reference is not a request to load from disk
        # when exposure is active. If supplied, retain the source consistency
        # check; an omitted reference uses the in-memory simulation result.
        xva_cube = _optional_filename(xva.parameter("cubeFile"))
        xva_scenario = _optional_filename(xva.parameter("scenarioFile"))
        if ((xva_cube is not None and xva_cube != cube_name)
                or (xva_scenario is not None and xva_scenario != scenario_name)):
            raise ValueError("CCS simulation and XVA cube or aggregation filenames differ")
        sim_files = tuple(name for name in (cube_name, scenario_name) if name is not None)
        xva_files = tuple(name for name in (raw_name, net_name, "xva.csv") if name is not None)
        if cube_name is None:
            omitted("scenario_cube", "simulation")
        if scenario_name is None:
            omitted("aggregation_scenario_data", "simulation")
        if raw_name is None:
            omitted("raw_npv_cube", "xva")
        if net_name is None:
            omitted("netting_cube", "xva")
        if xva.parameter("calculationType") == "NoLag":
            paired = build_paired_actual_date_run(assembly, scenario_backend=scenario_backend)
            if sim_files:
                assert cube_name is not None and scenario_name is not None
                transport = paired.transports()
                publish("scenario_cube", "simulation", {cube_name: transport.trade_cube})
                publish("aggregation_scenario_data", "simulation", {scenario_name: transport.scenarios})
            else:
                artifacts.append(_artifact("scenario_in_memory", "simulation", ()))
            mode = paired.policy.mpor_mode
            label = "paired_sticky_date_xva" if mode == "StickyDate" else "paired_actual_date_xva"
            publish(label, "xva", paired.xva_reports())
            paired.assert_sources_unchanged()
            return CcsCliManifest(
                tuple(active), MappingProxyType(reports), tuple(artifacts), True,
                f"source-owned paired {mode} {paired.policy.closeout_lag} NoLag CCS MPOR; {paired.policy.payment.value}"
                + (" with stored flows" if paired.policy.store_flows else " without stored flows"))
        try:
            run = build_original_exposure_ccs_xva(source, market=assembly, scenario_backend=scenario_backend)
        except UnsupportedCcsPaymentControlError:
            raise
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            if signed_mpor_requested:
                raise
            block("simulation", "simulation", sim_files, str(exc))
            block("xva", "xva", xva_files, str(exc))
        else:
            if dict(run.ordinary_pricing_t0_npv_base) != ordinary:
                raise ValueError("ordinary and scenario pricing source assembly differed")
            flow_ready = run.mpor_flow_depths is not None
            if sim_files:
                try:
                    if flow_ready:
                        cube_text, scenario_text = stream_ccs_mpor_producer_artifacts(assembly, run)
                    else:
                        cube_text, scenario_text = stream_lgm_simulation_artifacts(
                            run.market_run.generated_paths, run.market_run.pricing_market,
                            run.discounted_cube, assembly)
                except (ValueError, RuntimeError, ArithmeticError) as exc:
                    if flow_ready:
                        raise
                    block("simulation", "simulation", sim_files, str(exc))
                else:
                    assert cube_name is not None and scenario_name is not None
                    publish("scenario_cube", "simulation", {cube_name: cube_text})
                    publish("aggregation_scenario_data", "simulation", {scenario_name: scenario_text})
            else:
                # The active analytic ran and was used for XVA; neither
                # transport filename was selected. This is not a skipped run.
                artifacts.append(_artifact("scenario_in_memory", "simulation", ()))

            generic_net = net_name is not None and not run.active_exposure_by_netting_set
            if raw_name is not None or generic_net:
                raw_text, net_text = stream_ore_cube_reports(
                    run.discounted_cube, run.assignments, native_ties=flow_ready,
                    canonical_display_zero=flow_ready,
                    future_cashflow_depths=(run.mpor_flow_depths.bind(run.discounted_cube)[:, :, 1:, :]
                                            if flow_ready and raw_name is not None else None),
                    raw_requested=raw_name is not None, net_requested=generic_net)
                if raw_name is not None:
                    publish("raw_npv_cube", "xva", {raw_name: raw_text})
            net_profiles, trade_profiles = xva_exposure_profile_flags(xva.parameters)
            if run.active_exposure_by_netting_set:
                if net_name is not None:
                    net_text = stream_ore_net_cube_with_collateral(
                        run.discounted_cube, run.assignments, run.active_exposure_by_netting_set,
                        native_ties=flow_ready)
                    publish("netting_cube", "xva", {net_name: net_text})
                publish("active_csa_native_xva", "xva", render_original_exposure_ccs_native_reports(
                    run, netting_profiles=net_profiles, trade_profiles=trade_profiles))
                if flow_ready:
                    if net_profiles:
                        publish("active_csa_colva_and_disabled_cva_sensitivity", "xva",
                                run.mpor_collateral_side_reports)
                    else:
                        omitted("active_csa_colva_and_disabled_cva_sensitivity", "xva")
            else:
                if net_name is not None:
                    publish("netting_cube", "xva", {net_name: net_text})
                publish("cva_and_exposure", "xva", render_original_exposure_ccs_native_reports(
                    run, netting_profiles=net_profiles, trade_profiles=trade_profiles))
                if not net_profiles:
                    omitted("inactive_cva_sensitivity_and_colva", "xva")
                else:
                    try:
                        side = build_source_inactive_csa_side_reports(
                            assembly, netting_sets=tuple(run.profiles_by_netting_set), dates=run.discounted_cube.dates,
                            expected_netting_sha256=dict(run.source_sha256)["nettingFile"])
                    except (ValueError, RuntimeError, ArithmeticError) as exc:
                        block("inactive_side_reports", "xva",
                              tuple(filename for ns in run.profiles_by_netting_set for filename in (
                                  f"cva_sensitivity_nettingset_{ns}.csv", f"colva_nettingset_{ns}.csv")), str(exc))
                    else:
                        publish("inactive_cva_sensitivity_and_colva", "xva", side)
            if "DVA" not in run.requested_adjustments:
                omitted("DVA", "xva")
            if scenario_backend != "numpy":
                artifacts.append(MappingProxyType(dict(_artifact(
                    "scenario_backend", "simulation", (), requested=False),
                    backend=scenario_backend, device="cpu", dtype="float64",
                    scope="frozen-source primal swap pricing; native float32 cube and report composition",
                    source_sha256=dict(run.source_sha256))))
    else:
        for name in set(active).intersection({"simulation", "xva"}):
            block(name, name, (), "CCS original path route requires both simulation and XVA")

    for kind in set(active) - {"npv", "cashflow", "curves", "simulation", "xva"}:
        block(kind, kind, (), "analytic is outside the verified original CCS route")
    assembly.assert_sources_unchanged()
    complete = all(row["status"] == "COMPLETE" for row in artifacts if row["requested"])
    if flow_ready:
        return CcsCliManifest(tuple(active), MappingProxyType(reports), tuple(artifacts), complete,
                              "source-owned regular-grid Symmetric CCS MPOR and stored-flow reports")
    return CcsCliManifest(tuple(active), MappingProxyType(reports), tuple(artifacts), complete)
