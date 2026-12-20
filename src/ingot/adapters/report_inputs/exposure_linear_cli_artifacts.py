"""Publish actual computed linear LGM source reports and mark remaining gaps."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from ingot.adapters.report_inputs.exposure_lgm_simulation_reports import (
    stream_lgm_simulation_artifacts,
)
from ingot.adapters.report_inputs.exposure_linear_lgm_xva import (
    ExposureLinearLgmXvaRun, build_original_exposure_linear_lgm_xva,
)
from ingot.adapters.report_inputs.exposure_linear_lgm_reports import (
    render_linear_collateral_companions, render_original_exposure_linear_lgm_reports,
)
from ingot.adapters.report_inputs.cva_sensitivity_source import build_source_cva_sensitivity_reports
from ingot.adapters.scenario_inputs.exposure_linear_fx_scope import (
    ordinary_fx_forward_option_scope,
)
from ingot.reports.ore_cube import stream_ore_cube_reports, stream_ore_paired_raw_cube
from ingot.reports.ore_cube import stream_ore_net_cube_with_collateral
from ingot.adapters.report_inputs.inactive_csa_side_source import build_source_inactive_csa_side_reports
from ingot.reports.inactive_csa_side import render_inactive_colva_report


def _artifact(name, analytic, files=(), *, status="COMPLETE", blockers=(), requested=True):
    return {"name": name, "analytic": analytic, "requested": requested,
            "status": status, "output_files": tuple(files),
            "row_count": None, "blockers": tuple(blockers)}


def _safe(value: str | None, fallback: str) -> str:
    value = value or fallback
    if Path(value).name != value or Path(value).is_absolute() or value in {".", ".."}:
        raise ValueError(f"unsafe configured report filename {value!r}")
    return value


def build_linear_cli_path_artifacts(source: Path, *, run: ExposureLinearLgmXvaRun | None = None):
    """Return native report contents plus complete and explicitly blocked artifacts.

    All valuation runs before report serialization. The native schemas and
    configured filenames are shared with CCS; only the source adapter differs.
    """
    if run is None:
        from xml.etree import ElementTree as ET
        from ingot.adapters.report_inputs.ore_request import read_ore_report_request
        root = ET.parse(source).getroot()
        request = read_ore_report_request(root)
        xva_sensitivity_base = (
            "xvaSensitivity" in request.active_by_name
            and not request.by_name["xva"].active
        )
        run = build_original_exposure_linear_lgm_xva(
            source, allow_sensitivity_base=xva_sensitivity_base)
    assembly = run.source.assembly
    if assembly.entrypoint != Path(source).resolve():
        raise ValueError("linear path run differs from source entrypoint")
    assembly.assert_sources_unchanged()
    active = assembly.report_request.active_by_name
    sim = active["simulation"]
    xva = active.get("xva") or assembly.report_request.by_name["xva"]
    xva_requested = xva.active
    cube_name = _safe(sim.parameter("cubeFile"), "cube.csv.gz")
    scenario_name = _safe(sim.parameter("aggregationScenarioDataFileName"), "scenariodata.csv.gz")
    raw_name = _safe(xva.parameter("rawCubeOutputFile"), "rawcube.csv")
    net_name = _safe(xva.parameter("netCubeOutputFile"), "netcube.csv")
    if (xva.parameter("cubeFile") != cube_name or xva.parameter("scenarioFile") != scenario_name):
        raise ValueError("configured simulation and XVA cube or scenario filename differs")
    raw_source = assembly.source_files["simulationFile"].read_bytes()
    digest = sha256(raw_source).hexdigest()
    generated = run.source.calibrated_run.generated_paths
    if (dict(generated.source_sha256).get("simulation_xml") != digest
            or digest != assembly.simulation_source.source_sha256):
        raise ValueError("computed linear paths differ from the source simulation bytes")
    reports = {}
    artifacts = []

    def publish(name, analytic, values, *, requested=True):
        if set(values) & set(reports):
            raise ValueError("configured report filenames collide")
        reports.update(values)
        artifacts.append(_artifact(name, analytic, tuple(values), requested=requested))

    def block(name, analytic, files, reason):
        artifacts.append(_artifact(name, analytic, files, status="UNSUPPORTED", blockers=(reason,)))

    try:
        cube, scenario = stream_lgm_simulation_artifacts(
            generated, run.source.calibrated_run.pricing_market, run.discounted_cube,
            assembly, process=run.source.projection.model.process,
            double_precision=run.double_precision_cubes)
    except (ValueError, RuntimeError, ArithmeticError) as exc:
        block("simulation", "simulation", (cube_name, scenario_name), str(exc))
    else:
        publish("scenario_cube", "simulation", {cube_name: cube})
        publish("aggregation_scenario_data", "simulation", {scenario_name: scenario})

    native_active_wire = (
        not run.double_precision_cubes
        and bool(run.active_exposure_by_netting_set)
        and run.paired_closeout_raw_cube is None
    )
    if run.paired_closeout_raw_cube is not None:
        raw = stream_ore_paired_raw_cube(
            run.discounted_cube, run.paired_closeout_raw_cube, run.assignments)
        net = None
    else:
        native_fx_wire = (
            not run.double_precision_cubes
            and not run.active_exposure_by_netting_set
            and ordinary_fx_forward_option_scope(assembly, run.source.projection.model.process)
        )
        raw, net = stream_ore_cube_reports(
            run.discounted_cube, run.assignments, double_precision=run.double_precision_cubes,
            native_ties=native_fx_wire or native_active_wire,
            canonical_display_zero=native_fx_wire or native_active_wire)
    publish("raw_npv_cube", "xva", {raw_name: raw}, requested=xva_requested)
    if run.paired_closeout_raw_cube is not None:
        artifacts[-1].update({
            "mpor_mode":"StickyDate",
            "cashflow_mode":"NonePay",
            "depth_semantics":{"0":"default NPV divided by default numeraire",
                               "1":"raw closeout NPV rounded to float32"},
            "paired_default_closeout_dates":tuple(
                {"default":default.isoformat(),"closeout":closeout.isoformat()}
                for default,closeout in run.source.calibrated_run.generated_paths.closeout_grid.valuation_to_close_out),
        })
    cva_sensi = xva.parameter("cvaSensi", "N").strip().casefold() in {"y", "yes", "true", "1"}
    if run.active_exposure_by_netting_set:
        active_net = stream_ore_net_cube_with_collateral(
            run.discounted_cube, run.assignments, run.active_exposure_by_netting_set,
            closeout_depth=run.paired_closeout_raw_cube is not None, native_ties=native_active_wire)
        publish("netting_cube", "xva", {net_name: active_net}, requested=xva_requested)
        if run.paired_closeout_raw_cube is not None:
            artifacts[-1]["future_depth_semantics"]="paired default-date closeout exposure after settled collateral"
        publish("active_csa_native_xva", "xva",
                render_original_exposure_linear_lgm_reports(run), requested=xva_requested)
        if xva_requested:
            publish("netting_collateral_companions", "xva",
                    render_linear_collateral_companions(run, cva_sensitivity_active=cva_sensi))
        if cva_sensi:
            cva_reports = build_source_cva_sensitivity_reports(
                assembly, netting_sets=tuple(sorted(run.profiles_by_netting_set)),
                profiles_by_netting_set=run.profiles_by_netting_set,
                credit_by_netting_set=run.credit_by_netting_set,
                discount_reference=run.base_currency_discount_reference,
                expected_netting_sha256=dict(run.source_sha256)["nettingFile"])
            publish("active_cva_sensitivity", "xva", cva_reports)
            artifacts[-1]["scope"] = "source-configured CVA sensitivity on the fixed exposure profile"
    else:
        if run.paired_closeout_raw_cube is not None:
            net = stream_ore_net_cube_with_collateral(
                run.discounted_cube, run.assignments,
                run.active_exposure_by_netting_set, closeout_depth=True)
        publish("netting_cube", "xva", {net_name: net}, requested=xva_requested)

        publish("static_credit_and_exposure", "xva",
                render_original_exposure_linear_lgm_reports(run), requested=xva_requested)
        nets = tuple(sorted(run.profiles_by_netting_set))
        if cva_sensi:
            try:
                active_side = build_source_cva_sensitivity_reports(
                    assembly, netting_sets=nets,
                    profiles_by_netting_set=run.profiles_by_netting_set,
                    credit_by_netting_set=run.credit_by_netting_set,
                    discount_reference=run.base_currency_discount_reference,
                    expected_netting_sha256=dict(run.source_sha256)["nettingFile"])
                colva = {f"colva_nettingset_{name}.csv": render_inactive_colva_report(
                    name, run.discounted_cube.dates) for name in nets}
                publish("active_cva_sensitivity_and_inactive_colva", "xva",
                        {**active_side, **colva})
                artifacts[-1]["scope"] = "source-configured CVA sensitivity on the fixed exposure profile"
            except (ValueError, RuntimeError, ArithmeticError) as exc:
                block("cva_sensitivity", "xva",
                      tuple(f"cva_sensitivity_nettingset_{name}.csv" for name in nets), str(exc))
                block("collateral_profile", "xva",
                      tuple(f"colva_nettingset_{name}.csv" for name in nets), str(exc))
        elif xva_requested:
            try:
                side = build_source_inactive_csa_side_reports(
                    assembly, netting_sets=nets, dates=run.discounted_cube.dates,
                    expected_netting_sha256=dict(run.source_sha256)["nettingFile"])
            except (ValueError, RuntimeError, ArithmeticError) as exc:
                block("cva_sensitivity", "xva",
                      tuple(f"cva_sensitivity_nettingset_{name}.csv" for name in nets), str(exc))
                block("collateral_profile", "xva",
                      tuple(f"colva_nettingset_{name}.csv" for name in nets), str(exc))
            else:
                publish("inactive_cva_sensitivity_and_colva", "xva", side)
                artifacts[-1]["scope"] = "source-validated inactive analytics and CSA"
    # Explicit provenance, even if the full request is incomplete.
    artifacts.append(_artifact(
        "simulation_scope", "simulation", (), status="COMPLETE", requested=False,
    ) | {"factor_order": generated.factor_order,
         "full_sobol_factor_order": generated.full_factor_order,
         "omitted_trailing_factors": generated.full_factor_order[len(generated.factor_order):],
         "ignored_inactive_correlations": run.source.projection.ignored_inactive_correlations,
         "excluded_expired_trades": run.excluded_expired_trades,
         "computed_adjustments": run.computed_adjustments,
         "requested_adjustments": run.requested_adjustments,
         "source_sha256": dict(run.source_sha256)} |
         ({"cube_storage_precision": "float64"} if run.double_precision_cubes else {}) |
         ({"active_csa_diagnostic_netting_sets": tuple(sorted(run.active_exposure_by_netting_set))}
          if run.active_exposure_by_netting_set else {}))
    assembly.assert_sources_unchanged()
    return reports, tuple(artifacts)
