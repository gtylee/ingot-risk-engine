"""Explicit companion-input MinimalSetup compatibility CLI route."""
from __future__ import annotations

import csv
from hashlib import sha256
from io import StringIO
from itertools import chain
import json
import os
from pathlib import Path
import tempfile

from ingot.adapters.report_inputs.minimal_setup_reports import render_original_minimal_setup_reports
from ingot.adapters.scenario_inputs.minimal_setup_ore_compatibility import (
    run_minimal_setup_ore_compatibility)


def _csv(columns: tuple[str, ...], rows) -> str:
    stream = StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    return stream.getvalue()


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
