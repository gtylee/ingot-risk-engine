"""Source-bound ordinary MinimalSetup diagnostic CLI route."""
from __future__ import annotations

import csv
from hashlib import sha256
from io import StringIO
from itertools import chain
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from ingot.exposure.kernels import numeraire_paths_from_date_path
from ingot.reports.market_calibration import MARKET_CALIBRATION_FILENAME
from ingot.reports.market_calibration_full import (
    MARKET_CALIBRATION_CASHFLOWS_FILENAME,
)
from ingot.adapters.report_inputs.minimal_setup_analytic_contract import (
    minimal_setup_analytic_report_contract)
from ingot.adapters.report_inputs.minimal_setup_reports import render_original_minimal_setup_reports
from ingot.adapters.report_inputs.minimal_setup_calibration import (
    build_minimal_setup_default_calibration_reports,
)
from ingot.adapters.report_inputs.minimal_setup_simulation import (
    _ORE_SOURCE_COMMIT as MINIMAL_SETUP_SIMULATION_IO_COMMIT,
    render_minimal_setup_simulation_artifacts,
)
from ingot.adapters.minimal_setup_request import (
    MinimalSetupRequest, resolve_minimal_setup_request,
)
from ingot.adapters.minimal_setup_outputs import (
    rename_minimal_setup_outputs, write_minimal_setup_outputs,
)
from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.adapters.minimal_setup_source_views import resolved_minimal_setup_source_views


_SOURCE_FILES=("ore.xml","simulation.xml","curveconfig.xml","conventions.xml",
               "todaysmarket.xml","market_20160205_flat.txt","fixings_20160205.txt",
               "netting.xml","portfolio_swap.xml","pricingengine.xml")


def _csv(columns: tuple[str,...], rows) -> str:
    stream=StringIO(newline="")
    writer=csv.writer(stream,lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    return stream.getvalue()


def _partial_report_status(*, calibration_reports_emitted: bool) -> str:
    if calibration_reports_emitted:
        return ("partial; deterministic, calibration, joint path, cube, exposure and XVA "
                "diagnostic files are emitted; fresh native comparison and full ORE "
                "acceptance remain gated")
    return ("partial; deterministic, joint path, cube, exposure and XVA diagnostic "
            "files are emitted; market calibration report files are disabled by the "
            "curves analytic; fresh native comparison and full ORE acceptance remain gated")


def is_minimal_setup_candidate(ore_xml: Path) -> bool:
    """Route the MinimalSetup analytic capability to its fail-closed adapter."""
    try:
        path=Path(ore_xml)
        if path.is_symlink() or not path.is_file():
            return False
        root=ET.parse(path).getroot()
        if root.tag!="ORE":
            return False
        setup=root.findall("./Setup/Parameter[@name='asofDate']")
        active={
            (node.get("type") or "").strip()
            for node in root.findall("./Analytics/Analytic")
            if (node.findtext("./Parameter[@name='active']") or "N").strip().upper()=="Y"
        }
        markets={node.get("name","").strip() for node in root.findall("./Markets/Parameter")}
        return (len(setup)==1 and (setup[0].text or "").strip()=="2016-02-05"
                and {"npv","cashflow","curves"}.issubset(active)
                and {"lgmcalibration","fxcalibration","pricing","simulation"}.issubset(markets))
    except (OSError, ValueError, TypeError):
        return False


def run_original_minimal_setup_cli(ore_xml: Path, *, output_dir: Path | None = None) -> dict[str,object]:
    """Run the active supported analytics resolved from an ORE entrypoint.

    Source paths and outputs follow the parsed Setup and analytic references.
    The pathwise report remains diagnostic until native numerical acceptance.
    """
    request=resolve_minimal_setup_request(ore_xml)
    source_sha=request.source_sha256["ore.xml"]
    if output_dir is not None and Path(output_dir).is_symlink():
        raise ValueError("MinimalSetup outputPath must not be a symlink")
    output_dir=Path(output_dir).resolve() if output_dir is not None else request.output_root
    run_id=f"minimal-setup-ordinary:{source_sha}:{request.simulation_samples or 0}:{request.simulation_seed or 0}"
    source_views,native,companion=resolved_minimal_setup_source_views(request)
    reports=render_original_minimal_setup_reports(native,companion)
    calibration_reports=(build_minimal_setup_default_calibration_reports(native,companion)
                         if request.output_todays_market_calibration else None)
    if not request.simulation_active:
        unavailable_report_details=tuple(
            item for item in reports.unavailable_report_details
            if item[0]!="curves:today_market_calibration")
        result={
                "schema":"ingot-minimal-setup-ordinary-cli-diagnostic-v2",
                "source_ore_xml_sha256":source_sha,
                "raw_input_sha256":dict(request.source_sha256),
                "output_path":str(output_dir),
                "resolved_input_references":{
                    name:str(path) for name,path in request.files.items()},
                "selected_market_configurations":dict(request.selected_markets),
                "resolved_market_roles":{
                    role:{section:dict(mapping.values)
                          for section,mapping in resolved.objects.items()}
                    for role,resolved in resolve_market_roles(
                        ET.parse(request.ore_file).getroot(),request.files["todaysmarket.xml"]
                    ).items()},
                "ordinary_request_complete":True,
                "requested_analytics":reports.requested_analytics,
                "computed_deterministic_reports":reports.report_analytics,
                "computed_market_calibration_reports":(
                    (MARKET_CALIBRATION_FILENAME,MARKET_CALIBRATION_CASHFLOWS_FILENAME)
                    if calibration_reports is not None else ()),
                "market_calibration_manifest":({
                    "yield_curve_ids":calibration_reports.manifest.yield_curve_ids,
                    "fx_vol_ids":calibration_reports.manifest.fx_vol_ids,
                    "ir_vol_ids":calibration_reports.manifest.ir_vol_ids,
                    "helper_cashflow_rows":max(
                        0,len(calibration_reports.helper_cashflows_csv.splitlines())-1),
                } if calibration_reports is not None else None),
                "unavailable_report_details":unavailable_report_details,
                "blocked_analytics":[],
                "simulation_outputs_emitted":[],
                "native_ore_executable_run":False,
                "reference_outputs_read":False,
            }
        content=dict(reports.reports)
        if calibration_reports is not None:
            content[MARKET_CALIBRATION_FILENAME]=calibration_reports.market_calibration_csv
            content[MARKET_CALIBRATION_CASHFLOWS_FILENAME]=calibration_reports.helper_cashflows_csv
        content["ingot_minimal_setup_manifest.json"]=json.dumps(result,sort_keys=True,indent=2)+"\n"
        rename_minimal_setup_outputs(content,request)
        write_minimal_setup_outputs(content,output_dir)
        source_views.cleanup()
        return result
    from ingot.adapters.report_inputs.minimal_setup_xva_joint import (
        postprocess_minimal_setup_joint, render_minimal_setup_joint_cubes)
    from ingot.adapters.scenario_inputs.minimal_setup_joint_xva import (
        run_minimal_setup_joint_xva)
    joint_run=run_minimal_setup_joint_xva(
        native,companion,path_count=request.simulation_samples,run_id=run_id)
    xva_reports=postprocess_minimal_setup_joint(joint_run)
    simulation_cube_gzip,scenario_data_gzip=render_minimal_setup_simulation_artifacts(
        joint_run,native)
    numeraires=numeraire_paths_from_date_path(
        joint_run.paths.grid.calendar_dates,joint_run.numeraires_eur,
        clock_id=joint_run.paths.grid.model_clock,identity=joint_run.paths.identity)
    discounted_cube=joint_run.portfolio_cube.deflated(numeraires,view="ordinary_overlay")
    deflated_marks=np.asarray(discounted_cube.values[0],dtype=float).T
    source_numeraires=np.asarray(joint_run.numeraires_eur,dtype=float)
    source_deflated_marks=np.asarray(
        np.asarray(joint_run.raw_marks_eur,dtype=float)/source_numeraires,
        dtype=np.float32).astype(float)
    source_deflated_marks[0,:]=np.asarray(
        joint_run.raw_marks_eur[0,:],dtype=float)/source_numeraires[0,:]
    ordinary_npv=joint_run.contract.npv
    scenario_t0=float(joint_run.raw_marks_eur[0,0])
    if (abs(scenario_t0-ordinary_npv)>1e-8
            or joint_run.paths.identity.run_id!=run_id
            or joint_run.paths.identity.path_ids!=tuple(range(request.simulation_samples))
            or xva_reports.actual_samples != request.simulation_samples
            or xva_reports.requested_samples != request.simulation_samples):
        raise ArithmeticError("ordinary report NPV and raw XVA t0 differ")
    if (not np.all(deflated_marks[0,:] == ordinary_npv)
            or not np.all(source_deflated_marks[0,:] == ordinary_npv)
            or not np.array_equal(
                source_deflated_marks[1:],
                np.asarray(deflated_marks[1:],dtype=np.float32).astype(float))):
        raise ArithmeticError(
            "ORE float cube must be deflate-first float32 of the high-precision cube with exact t0 overlay")
    calibration_detail=tuple(item for item in reports.unavailable_report_details
                             if item[0]=="curves:today_market_calibration")
    if len(calibration_detail)!=1:
        raise ValueError("MinimalSetup report bundle did not declare its calibration report boundary")
    unavailable_report_details=tuple(
        item for item in reports.unavailable_report_details
        if item[0]!="curves:today_market_calibration")
    result={
        "schema":"ingot-minimal-setup-ordinary-cli-diagnostic-v2",
        "source_ore_xml_sha256":source_sha,
        "raw_input_sha256":dict(request.source_sha256),
        "resolved_input_references":{name:str(path) for name,path in request.files.items()},
        "output_path":str(output_dir),
        "simulation_pricing_engine_sha256":request.simulation_engine_sha256,
        "selector_resolution":{
            "source":"parsed ORE Markets selectors and selected object mappings",
            "selected":dict(request.selected_markets),
            "resolved_object_mappings":{
                role:{section:dict(mapping.values)
                      for section,mapping in resolved.objects.items()}
                for role,resolved in resolve_market_roles(
                    ET.parse(request.ore_file).getroot(),request.files["todaysmarket.xml"]
                ).items()},
            "resolved_view_ore_xml_sha256":sha256((native/"ore.xml").read_bytes()).hexdigest(),
            "pythonore_view_ore_xml_sha256":sha256((companion/"ore.xml").read_bytes()).hexdigest(),
        },
        "ordinary_request_complete":False,
        "requested_analytics":reports.requested_analytics,
        "computed_deterministic_reports":reports.report_analytics,
        "computed_market_calibration_reports":(
            (MARKET_CALIBRATION_FILENAME,MARKET_CALIBRATION_CASHFLOWS_FILENAME)
            if calibration_reports is not None else ()),
        "market_calibration_manifest":({
            "yield_curve_ids":calibration_reports.manifest.yield_curve_ids,
            "fx_vol_ids":calibration_reports.manifest.fx_vol_ids,
            "ir_vol_ids":calibration_reports.manifest.ir_vol_ids,
            "helper_cashflow_rows":max(
                0,len(calibration_reports.helper_cashflows_csv.splitlines())-1),
        } if calibration_reports is not None else None),
        "computed_pathwise_diagnostic":joint_run.scope,
        "computed_pathwise_reports":(
            request.analytics["xva"]["rawCubeOutputFile"],
            request.analytics["xva"]["netCubeOutputFile"],"exposure_nettingset_CPTY_A.csv",
            "exposure_trade_Swap_20y.csv","xva.csv"),
        "computed_simulation_intermediates":(
            request.analytics["simulation"]["cubeFile"],
            request.analytics["simulation"]["aggregationScenarioDataFileName"]),
        "simulation_artifact_source_commit":MINIMAL_SETUP_SIMULATION_IO_COMMIT,
        "simulation_artifact_sha256":{
            request.analytics["simulation"]["cubeFile"]:sha256(simulation_cube_gzip).hexdigest(),
            request.analytics["simulation"]["aggregationScenarioDataFileName"]:
                sha256(scenario_data_gzip).hexdigest(),
        },
        "analytic_report_contract":minimal_setup_analytic_report_contract(
            request.ore_file.parent,diagnostic_dva_eur=xva_reports.dva),
        "blocked_analytics":reports.blocked_analytics,
        "unavailable_report_details":unavailable_report_details,
        "path_count":request.simulation_samples,
        "seed":request.simulation_seed,
        "run_id":joint_run.paths.identity.run_id,
        "source_hashes":{**{f"resolved-view-{name}":digest for name,digest in
                             {name:sha256((native/name).read_bytes()).hexdigest()
                      for name in _SOURCE_FILES if (native/name).is_file()}.items()},
                         **{f"pythonore-view-{name}":digest for name,digest
                            in joint_run.companion_input_sha256},
                         "source_simulation":joint_run.paths.source_simulation_sha256,
                         "source_curve_eur":joint_run.paths.eur_curve_fingerprint,
                         "source_curve_gbp":joint_run.paths.gbp_curve_fingerprint,
                         "source_model_eur":joint_run.paths.eur_parameter_fingerprint,
                         "source_model_gbp":joint_run.paths.gbp_parameter_fingerprint,
                         "joint_calibration":joint_run.calibration.fit_fingerprint,
                         "source_stream":joint_run.stream_fingerprint,
                         "credit_market":xva_reports.credit_market_sha256,
                         "deflated_cube":xva_reports.path_cube_sha256},
        "joint_calibration_source_sha256":dict(joint_run.calibration.source_hashes),
        "calibration_max_abs_price_residuals":{
            "EUR":max(map(abs,joint_run.calibration.eur_fit.price_residuals)),
            "GBP":max(map(abs,joint_run.calibration.gbp_fit.price_residuals)),
            "GBPEUR":max(map(abs,joint_run.calibration.fx_fit.price_residuals)),
        },
        "joint_path_state_sha256":joint_run.state_sha256,
        "raw_mark_cube_sha256":sha256(joint_run.raw_marks_eur.tobytes(order="C")).hexdigest(),
        "deflated_cube_sha256":sha256(deflated_marks.tobytes(order="C")).hexdigest(),
        "high_precision_diagnostic_cube_sha256":sha256(
            deflated_marks.tobytes(order="C")).hexdigest(),
        "float_cube_deflated_sha256":sha256(
            source_deflated_marks.tobytes(order="C")).hexdigest(),
        "metrics_eur":{"ordinary_npv":ordinary_npv,
                        "scenario_t0":scenario_t0,
                        "cva":xva_reports.cva,
                        "dva_diagnostic_not_requested":xva_reports.dva},
        "process_clock":"Actual/Actual (ISDA)",
        "calibration_clock":"ACT/360",
        "source_curve_clock":"EUR ACT/360; GBP ACT/365F",
        "calibration_convention":"source EUR/GBP ORE proRata swaptions and GBPEUR cross-currency options; kappa 0.03",
        "source_observation_grid":"81x6M EUR/GBP; joint IR:EUR, IR:GBP and FX:GBPEUR factors",
        "market_view":"ORE sampled tenors; discount uses process time and forwarding uses observation-date time",
        "random_stream":"SobolBrownianBridge / JoeKuoD7 / Steps / seed 42 from raw simulation.xml",
        "cube_file_value_unit":"EUR/numeraire; float-backed ORE NPVCube, same stored values as rawcube",
        "diagnostic_cube_value_unit":"EUR/numeraire; separate high-precision binary64 path marks",
        "raw_net_cube_value_unit":"EUR/numeraire; four-decimal ORE XVA report",
        "sample_count_status":xva_reports.sample_count_status,
        "report_status":_partial_report_status(
            calibration_reports_emitted=calibration_reports is not None),
        "native_ore_executable_run":False,
        "reference_outputs_read":False,
    }
    content=dict(reports.reports)
    if calibration_reports is not None:
        content[MARKET_CALIBRATION_FILENAME]=calibration_reports.market_calibration_csv
        content[MARKET_CALIBRATION_CASHFLOWS_FILENAME]=calibration_reports.helper_cashflows_csv
    content["cube.csv.gz"]=simulation_cube_gzip
    content["scenariodata.csv.gz"]=scenario_data_gzip
    content["rawcube.csv"],content["netcube.csv"] = render_minimal_setup_joint_cubes(
        discounted_cube,source_npv_marks=joint_run.raw_marks_eur.T,
        source_numeraires=joint_run.numeraires_eur.T)
    content["exposure_nettingset_CPTY_A.csv"] = xva_reports.netting_exposure_report.to_csv()
    content["exposure_trade_Swap_20y.csv"] = xva_reports.trade_exposure_report.to_csv()
    content["xva.csv"] = xva_reports.xva_report.to_csv()
    content["ingot_compatibility_xva.json"]=json.dumps(result,sort_keys=True,indent=2)+"\n"
    dates=joint_run.paths.grid.calendar_dates
    process_times=joint_run.paths.grid.model_times
    cube_rows=chain((("Swap_20y","CPTY_A",0,dates[0].isoformat(),0,0,
                      format(float(deflated_marks[0,0]),".17g"),
                      "EUR/numeraire"),),
                    (("Swap_20y","CPTY_A",i,day.isoformat(),path+1,0,
                      format(float(deflated_marks[i,path]),".17g"),
                      "EUR/numeraire")
                     for i,day in enumerate(dates[1:],start=1)
                     for path in range(request.simulation_samples)))
    content["ingot_compatibility_cube.csv"]=_csv(
        ("TradeId","NettingSet","DateIndex","Date","Sample","Depth","Value","ValueUnit"),
        cube_rows)
    exposure=xva_reports.profile
    content["ingot_compatibility_exposure.csv"]=_csv(
        ("Date","ProcessTime","EPE","ENE","PFE","ValueUnit"),
        ((day.isoformat(),format(float(t),".15g"),format(float(e),".15g"),
          format(float(n),".15g"),format(float(q),".15g"),"EUR/numeraire")
         for day,t,e,n,q in zip(exposure.dates,process_times,
                                 exposure.epe,exposure.ene,exposure.pfe)))
    rename_minimal_setup_outputs(content,request)
    content["ingot_compatibility_xva.json"]=json.dumps(result,sort_keys=True,indent=2)+"\n"
    write_minimal_setup_outputs(content,output_dir)
    source_views.cleanup()
    return result
