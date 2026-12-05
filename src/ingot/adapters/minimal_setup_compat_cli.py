"""Explicit original MinimalSetup compatibility mode for the ingot CLI."""
from __future__ import annotations

import csv
from hashlib import sha256
from io import StringIO
from itertools import chain
import json
import os
from pathlib import Path
import tempfile
from contextlib import contextmanager
from xml.etree import ElementTree as ET

import numpy as np

from ingot.exposure.kernels import numeraire_paths_from_date_path
from ingot.reports.market_calibration import MARKET_CALIBRATION_FILENAME
from ingot.reports.market_calibration_full import (
    MARKET_CALIBRATION_CASHFLOWS_FILENAME,
)
from ingot.adapters.report_inputs.minimal_setup_reports import render_original_minimal_setup_reports
from ingot.adapters.report_inputs.minimal_setup_calibration import (
    build_minimal_setup_default_calibration_reports,
)
from ingot.adapters.report_inputs.minimal_setup_simulation import (
    _ORE_SOURCE_COMMIT as MINIMAL_SETUP_SIMULATION_IO_COMMIT,
    render_minimal_setup_simulation_artifacts,
)
from ingot.adapters.scenario_inputs.minimal_setup_ore_compatibility import (
    run_minimal_setup_ore_compatibility)


_ORIGINAL_ORE_SHA="5e40e2e3ba2e130bede875567ca9ad906c61fd7af26d4eed1cf71cb145d8079a"
_NORMALIZED_ORE_SHA="6c70f82ec28c02051b352f4c63b859e8fa15c4341b41347802f9fae74f4f0f98"
_SOURCE_FILES=("ore.xml","simulation.xml","curveconfig.xml","conventions.xml",
               "todaysmarket.xml","market_20160205_flat.txt","fixings_20160205.txt",
               "netting.xml","portfolio_swap.xml","pricingengine.xml")


def minimal_setup_analytic_report_contract(
    native_input: Path, *, diagnostic_dva_eur: float,
) -> dict[str, object]:
    """Describe exact requested simulation/XVA artifacts without claiming acceptance."""
    root=ET.parse(Path(native_input)/"ore.xml").getroot()
    active={}
    for analytic in root.findall("./Analytics/Analytic"):
        params={node.get("name", ""): (node.text or "").strip()
                for node in analytic.findall("./Parameter")}
        if params.get("active", "N").upper()=="Y":
            kind=analytic.get("type", "").strip()
            if not kind or kind in active:
                raise ValueError("MinimalSetup analytic report contract has duplicate/empty analytic")
            active[kind]=params
    if set(active)!={"npv","cashflow","curves","simulation","xva"}:
        raise ValueError("MinimalSetup requested analytics differ from the pinned report contract")

    simulation=active["simulation"]
    xva=active["xva"]
    expected_simulation={
        "simulationConfigFile":"simulation.xml",
        "pricingEnginesFile":"../../Input/pricingengine.xml",
        "cubeFile":"cube.csv.gz",
        "aggregationScenarioDataFileName":"scenariodata.csv.gz",
        "baseCurrency":"EUR",
    }
    expected_xva={
        "csaFile":"netting.xml", "cubeFile":"cube.csv.gz",
        "scenarioFile":"scenariodata.csv.gz", "baseCurrency":"EUR",
        "exposureProfiles":"Y", "exposureProfilesByTrade":"Y",
        "cva":"Y", "dva":"N", "dvaName":"BANK", "fva":"N",
        "fvaBorrowingCurve":"BANK_EUR_BORROW", "fvaLendingCurve":"BANK_EUR_LEND",
        "colva":"N", "collateralFloor":"N", "quantile":"0.95",
        "calculationType":"Symmetric", "allocationMethod":"None",
        "marginalAllocationLimit":"1.0", "exerciseNextBreak":"N",
        "rawCubeOutputFile":"rawcube.csv", "netCubeOutputFile":"netcube.csv",
    }
    if (any(simulation.get(key)!=value for key,value in expected_simulation.items())
            or any(xva.get(key)!=value for key,value in expected_xva.items())):
        raise ValueError("MinimalSetup simulation/XVA parameters differ from the pinned contract")

    pathwise_reports={
        "rawcube.csv":"rawcube", "netcube.csv":"netcube",
        "exposure_nettingset_CPTY_A.csv":"exposure_nettingset",
        "exposure_trade_Swap_20y.csv":"exposure_trade", "xva.csv":"xva",
    }
    return {
        "schema":"ingot-minimal-setup-analytic-report-contract-v1",
        "requested_analytics":["simulation","xva"],
        "simulation":{
            "requested":True,
            "required_intermediate_artifacts":[
                simulation["cubeFile"],simulation["aggregationScenarioDataFileName"]],
            "emitted_intermediate_artifacts":[
                simulation["cubeFile"],simulation["aggregationScenarioDataFileName"]],
            "emitted_artifact_formats":{
                simulation["cubeFile"]:"ORE NPVCubeWithMetaData gzip",
                simulation["aggregationScenarioDataFileName"]:
                    "ORE AggregationScenarioData gzip",
            },
            "diagnostic_reports":{
                "rawcube.csv":"ORE XVA raw-cube report; not the simulation cubeFile",
                "netcube.csv":"ORE XVA net-cube report; not the simulation cubeFile",
            },
            "status":"SOURCE_FORMAT_EMITTED_NATIVE_COMPARISON_PENDING",
            "native_numerical_acceptance":"NOT_RUN",
        },
        "xva":{
            "requested":True,
            "requested_components":{
                "CVA":xva["cva"]=="Y",
                "DVA":xva["dva"]=="Y",
                "FVA":xva["fva"]=="Y",
                "COLVA":xva["colva"]=="Y",
                "exposureProfiles":xva["exposureProfiles"]=="Y",
                "exposureProfilesByTrade":xva["exposureProfilesByTrade"]=="Y",
                "rawCube":bool(xva.get("rawCubeOutputFile")),
                "netCube":bool(xva.get("netCubeOutputFile")),
            },
            "requested_reports":list(pathwise_reports),
            "report_schemas":pathwise_reports,
            "reported_but_not_requested_components":{
                "DVA":{
                    "request_parameter":"dva", "requested":False,
                    "report_column":"DVA", "classification":"DIAGNOSTIC_ONLY",
                    "value_eur":float(diagnostic_dva_eur),
                    "included_in_requested_acceptance":False,
                },
            },
            "structural_contract":"DECLARED; checked by the raw-only report validator",
            "internal_consistency_contract":"source binding, schemas, row keys, and linked numeric reports",
            "native_numerical_acceptance":"NOT_RUN",
            "status":"DIAGNOSTIC_ONLY_PENDING_NATIVE_COMPARISON",
        },
        "full_requested_analytics_acceptance":"NOT_ACHIEVED",
    }


def _csv(columns: tuple[str,...], rows) -> str:
    stream=StringIO(newline="")
    writer=csv.writer(stream,lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    return stream.getvalue()


def is_original_minimal_setup_ore(ore_xml: Path) -> bool:
    """Recognize the exact packaged original input by its raw XML digest."""
    path=Path(ore_xml)
    try:
        return (path.name=="ore.xml" and path.parent.name=="Input"
                and not path.is_symlink() and path.is_file()
                and sha256(path.read_bytes()).hexdigest()==_ORIGINAL_ORE_SHA)
    except OSError:
        return False


@contextmanager
def _packaged_default_selector_view(native_input: Path):
    """Derive the known ORE default-selector view from exact raw inputs.

    Original ORE selects ``libor`` while this pinned MinimalSetup defines one
    ``default`` market configuration. The exact XML digest and four selector
    values are checked before making the deterministic selector-only view
    consumed by existing market builders. No companion checkout or expected
    output is read.
    """
    native=Path(native_input)
    raw_ore=(native/"ore.xml").read_bytes()
    if sha256(raw_ore).hexdigest()!=_ORIGINAL_ORE_SHA:
        raise ValueError("unchanged packaged MinimalSetup ore.xml required")
    root=ET.fromstring(raw_ore)
    selections=root.findall("./Markets/Parameter")
    if (tuple(node.get("name") for node in selections)!=
            ("lgmcalibration","fxcalibration","pricing","simulation")
            or any((node.text or "").strip()!="libor" for node in selections)):
        raise ValueError("original MinimalSetup libor selector contract differs")
    normalized=raw_ore.replace(b">libor</Parameter>",b">default</Parameter>")
    if (raw_ore.count(b">libor</Parameter>")!=4
            or sha256(normalized).hexdigest()!=_NORMALIZED_ORE_SHA):
        raise ValueError("MinimalSetup selector normalization is outside the packaged contract")
    with tempfile.TemporaryDirectory(prefix="ingot-minimal-setup-source-") as temporary:
        companion=Path(temporary)
        for name in _SOURCE_FILES:
            source=native/name
            if source.is_symlink() or not source.is_file():
                raise ValueError(f"MinimalSetup raw source {name} must be a regular file")
            target=companion/name
            target.write_bytes(normalized if name=="ore.xml" else source.read_bytes())
        yield companion


def run_original_minimal_setup_cli(ore_xml: Path, *, output_dir: Path | None = None) -> dict[str,object]:
    """Run the ordinary one-argument CLI's exact-input joint-path diagnostic.

    It emits supported deterministic reports, source-bound market calibration
    reports, ORE-schema raw/net cubes, and separately labelled pathwise/XVA
    diagnostics. The return manifest remains incomplete because fresh native
    comparison and full ORE acceptance have not been completed.
    """
    original_path=Path(ore_xml)
    if original_path.is_symlink():
        raise ValueError("original MinimalSetup ore.xml must not be a symlink")
    path=original_path.resolve(strict=True)
    if not is_original_minimal_setup_ore(path):
        raise ValueError("ordinary MinimalSetup routing requires the exact packaged ore.xml")
    native=path.parent
    source_sha=sha256(path.read_bytes()).hexdigest()
    case_root=native.parent
    output_dir=Path(output_dir) if output_dir is not None else case_root/"Output"
    if output_dir.is_symlink():
        raise ValueError("MinimalSetup Output must not be a symlink")
    run_id=f"minimal-setup-ordinary:{source_sha}:1000:42"
    with _packaged_default_selector_view(native) as companion:
        reports=render_original_minimal_setup_reports(native,companion)
        calibration_reports=build_minimal_setup_default_calibration_reports(
            native,companion)
        from ingot.adapters.report_inputs.minimal_setup_xva_joint import (
            postprocess_minimal_setup_joint, render_minimal_setup_joint_cubes)
        from ingot.adapters.scenario_inputs.minimal_setup_joint_xva import (
            run_minimal_setup_joint_xva)
        joint_run=run_minimal_setup_joint_xva(
            native,companion,path_count=1000,run_id=run_id)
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
            or joint_run.paths.identity.path_ids!=tuple(range(1000))
            or xva_reports.actual_samples != 1000
            or xva_reports.requested_samples != 1000):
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
        "schema":"ingot-minimal-setup-ordinary-cli-diagnostic-v1",
        "source_ore_xml_sha256":source_sha,
        "raw_input_sha256":{name:sha256((native/name).read_bytes()).hexdigest()
                             for name in _SOURCE_FILES},
        "selector_resolution":{
            "source":"raw ore.xml Markets selectors",
            "selected":"libor",
            "resolved_configuration":"default",
            "normalized_ore_xml_sha256":_NORMALIZED_ORE_SHA,
        },
        "ordinary_request_complete":False,
        "requested_analytics":reports.requested_analytics,
        "computed_deterministic_reports":reports.report_analytics,
        "computed_market_calibration_reports":(
            MARKET_CALIBRATION_FILENAME,MARKET_CALIBRATION_CASHFLOWS_FILENAME),
        "market_calibration_manifest":{
            "yield_curve_ids":calibration_reports.manifest.yield_curve_ids,
            "fx_vol_ids":calibration_reports.manifest.fx_vol_ids,
            "ir_vol_ids":calibration_reports.manifest.ir_vol_ids,
            "helper_cashflow_rows":max(
                0,len(calibration_reports.helper_cashflows_csv.splitlines())-1),
        },
        "computed_pathwise_diagnostic":joint_run.scope,
        "computed_pathwise_reports":(
            "rawcube.csv","netcube.csv","exposure_nettingset_CPTY_A.csv",
            "exposure_trade_Swap_20y.csv","xva.csv"),
        "computed_simulation_intermediates":("cube.csv.gz","scenariodata.csv.gz"),
        "simulation_artifact_source_commit":MINIMAL_SETUP_SIMULATION_IO_COMMIT,
        "simulation_artifact_sha256":{
            "cube.csv.gz":sha256(simulation_cube_gzip).hexdigest(),
            "scenariodata.csv.gz":sha256(scenario_data_gzip).hexdigest(),
        },
        "analytic_report_contract":minimal_setup_analytic_report_contract(
            native,diagnostic_dva_eur=xva_reports.dva),
        "blocked_analytics":reports.blocked_analytics,
        "unavailable_report_details":unavailable_report_details,
        "path_count":1000,
        "seed":42,
        "run_id":joint_run.paths.identity.run_id,
        "source_hashes":{**{f"raw-{name}":digest for name,digest in
                             {name:sha256((native/name).read_bytes()).hexdigest()
                              for name in _SOURCE_FILES}.items()},
                         **{f"normalized-{name}":digest for name,digest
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
        "report_status":"partial; deterministic, calibration, joint path, cube, exposure and XVA diagnostic files are emitted; fresh native comparison and full ORE acceptance remain gated",
        "native_ore_executable_run":False,
        "reference_outputs_read":False,
    }
    content=dict(reports.reports)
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
                     for path in range(1000)))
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
    output_dir.mkdir(parents=True,exist_ok=True)
    staged=[]
    try:
        for name,text in content.items():
            target=output_dir/name
            fd,temp=tempfile.mkstemp(prefix=f".{name}.",suffix=".tmp",dir=output_dir)
            temp_path=Path(temp)
            payload=text if isinstance(text,bytes) else text.encode("utf-8")
            with os.fdopen(fd,"wb") as stream:
                stream.write(payload)
            staged.append((temp_path,target))
        for temp_path,target in staged:
            os.replace(temp_path,target)
    finally:
        for temp_path,_ in staged:
            temp_path.unlink(missing_ok=True)
    return result


def run_minimal_setup_compatibility_cli(
    ore_xml: Path, pinned_input: Path, output_dir: Path,
) -> dict[str,object]:
    """Validate all raw inputs, calculate, then publish labelled diagnostics.

    The ordinary run gate remains unchanged. This explicit mode requires the
    companion pinned source checkout because existing source market builders
    bind its default-selector market identity separately from original ORE's
    libor selector. No expected output is read at runtime.
    """
    if Path(ore_xml).is_symlink() or Path(pinned_input).is_symlink():
        raise ValueError("regular original and pinned input paths required")
    ore_xml=Path(ore_xml).resolve(strict=True)
    pinned_input=Path(pinned_input).resolve(strict=True)
    output_dir=Path(output_dir).resolve()
    if ore_xml.name!="ore.xml" or ore_xml.parent.name!="Input":
        raise ValueError("original MinimalSetup Input/ore.xml regular file required")
    native_input=ore_xml.parent
    if (not pinned_input.is_dir() or pinned_input.is_symlink()
            or output_dir==native_input or output_dir.is_relative_to(native_input)
            or output_dir==pinned_input or output_dir.is_relative_to(pinned_input)):
        raise ValueError("pinned input must be a directory and diagnostic output must be separate")
    source_sha=sha256(ore_xml.read_bytes()).hexdigest()
    reports=render_original_minimal_setup_reports(native_input,pinned_input)
    run_id=f"minimal-setup-ore-compat:{source_sha}:1000"
    result=run_minimal_setup_ore_compatibility(native_input,pinned_input,
        path_count=1000,run_id=run_id)
    if (abs(result.ordinary_t0-float(
            next(csv.DictReader(StringIO(reports.reports["npv.csv"])))['NPV']))>5e-7
            or result.paths.identity.run_id!=run_id
            or len(result.paths.identity.path_ids)!=1000):
        raise ArithmeticError("deterministic report and 1000-path compatibility run differ")
    dates=result.paths.grid.calendar_dates
    cube_rows=chain((("Swap_20y","CPTY_A",0,dates[0].isoformat(),0,0,
                      format(result.ordinary_t0,".15g"),"EUR/numeraire"),),
                    (("Swap_20y","CPTY_A",i,day.isoformat(),path+1,0,
                      format(float(result.cube_marks_eur[i,path]),".15g"),
                      "EUR/numeraire")
                     for i,day in enumerate(dates[1:],start=1)
                     for path in range(1000)))
    exposure_rows=((day.isoformat(),format(t,".15g"),
                    format(result.exposures.epe[i],".15g"),
                    format(result.exposures.ene[i],".15g"),
                    format(result.exposures.pfe[i],".15g"),
                    "EUR/numeraire")
                   for i,(day,t) in enumerate(zip(dates,result.paths.grid.model_times)))
    manifest={
        "schema":"ingot-minimal-setup-ore-compat-v1",
        "scope":result.scope,
        "source_ore_xml_sha256":source_sha,
        "source_simulation_sha256":result.source_simulation_sha256,
        "market_source_digest":reports.source_digest,
        "run_id":run_id,
        "path_count":1000,
        "observation_count":len(dates)-1,
        "process_clock":"ACT/ACT-ISDA",
        "source_curve_clock":"ACT/360",
        "measure":"LGM",
        "cube_unit":"EUR/numeraire",
        "stream_fingerprint":result.paths.stream_fingerprint,
        "eur_model_fingerprint":result.paths.model_fingerprints["EUR"],
        "eur_curve_fingerprint":result.paths.curve_fingerprints["EUR"],
        "ordinary_npv_eur":result.ordinary_t0,
        "diagnostic_cva_eur":result.xva.cva,
        "diagnostic_dva_eur_not_requested":result.xva.dva,
        "backfilled_coupon_count":result.backfilled_coupon_count,
        "requested_analytics":reports.requested_analytics,
        "deterministic_report_analytics":reports.report_analytics,
        "blocked_analytics":reports.blocked_analytics,
        "unavailable_report_details":reports.unavailable_report_details,
        "native_ore_executable_run":False,
        "native_output_comparison_performed":False,
    }
    contents=dict(reports.reports)
    contents["ingot_compatibility_cube.csv"]=_csv(
        ("TradeId","NettingSet","DateIndex","Date","Sample","Depth","Value","ValueUnit"),
        cube_rows)
    contents["ingot_compatibility_exposure.csv"]=_csv(
        ("Date","ProcessTime","EPE","ENE","PFE","ValueUnit"),exposure_rows)
    contents["ingot_compatibility_manifest.json"]=json.dumps(
        manifest,sort_keys=True,indent=2)+"\n"
    output_dir.mkdir(parents=True,exist_ok=True)
    staged=[]
    try:
        for name,content in contents.items():
            target=output_dir/name
            fd,temp=tempfile.mkstemp(prefix=f".{name}.",suffix=".tmp",dir=output_dir)
            path=Path(temp)
            with os.fdopen(fd,"w",encoding="utf-8",newline="") as stream:
                stream.write(content)
            staged.append((path,target))
        for path,target in staged:
            os.replace(path,target)
    finally:
        for path,_ in staged:
            path.unlink(missing_ok=True)
    return manifest
