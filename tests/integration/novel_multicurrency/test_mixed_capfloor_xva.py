"""Selective fresh native evidence for genuinely cross-product netting and paths."""
from __future__ import annotations

import csv
import gzip
import json
import os
import shutil
from xml.etree import ElementTree as ET

import pytest

from .cases import (original_sources, _cap, _treasury, _set, _stage, _execute,
                    _raw_hashes, _rows, _matching_cells, FLOW_KEYS, FLOW_TOL)

pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
    reason="mixed source portfolios require selective fresh native ORE comparison")


def _mixed_options_and_irs(source):
    root=ET.parse(source/"Exposure/Input/portfolio_capfloor.xml").getroot()
    cap=_cap(root.find("Trade[@id='cap_01']"),"Option-Cap","CPTY_A",2_400_000,.033,"20210209","Short")
    floor=_cap(root.find("Trade[@id='floor_01']"),"Option-Floor","CPTY_B",1_850_000,.005,"20220209","Long")
    irs=_treasury(source)[2]
    irs.set("id","Hedge-GBP")
    _set(irs,"Envelope/CounterParty","CPTY_A")
    _set(irs,"Envelope/NettingSetId","CPTY_A")
    return cap,floor,irs


def _mixed_stage(source, destination):
    case=_stage(source,destination,"capfloor",_mixed_options_and_irs(source),base="EUR",
                analytics=("npv","cashflow","simulation","xva"),seed=347)
    entrypoint=case/"Input/ore.xml"
    tree=ET.parse(entrypoint)
    # Scope only ordinary valuation, scenario/cube and static credit; native
    # extra-results and today's-market calibration are not asserted here.
    npv=tree.getroot().find("./Analytics/Analytic[@type='npv']")
    for parameter in npv.findall("Parameter"):
        if parameter.get("name") in {"additionalResults","additionalResultsReportPrecision"}:
            npv.remove(parameter)
    tree.write(entrypoint)
    return case


def _direct_lognormal_optionlets(case):
    """Replace only the selected USD surface with a complete direct grid."""
    config=case.parent/"Input/curveconfig.xml"
    tree=ET.parse(config)
    node=next(row for row in tree.getroot().findall("./CapFloorVolatilities/CapFloorVolatility")
              if row.findtext("CurveId")=="USD_CF_N")
    for tag,value in (("VolatilityType","Lognormal"),("InputType","OptionletVolatilities"),
                      ("InterpolateOn","OptionletVolatilities"),
                      ("TimeInterpolation","LinearFlat"),("StrikeInterpolation","LinearFlat")):
        child=node.find(tag)
        if child is None: child=ET.SubElement(node,tag)
        child.text=value
    tree.write(config)
    period=node.findtext("IborIndex").rsplit("-",1)[-1]
    rows=[]
    for expiry in node.findtext("Tenors").split(","):
        for strike in node.findtext("Strikes").split(","):
            rows.append(f"20160205 CAPFLOOR/RATE_LNVOL/USD/{expiry}/{period}/0/0/{strike.strip()} 0.20")
    market=case.parent/"Input/market_20160205.txt"
    market.write_text(market.read_text().rstrip()+"\n"+"\n".join(rows)+"\n")


def _stored_values(case, filename, keys):
    raw=(case/"Output"/filename).read_bytes()
    if raw[:2]==b"\x1f\x8b": raw=gzip.decompress(raw)
    rows=list(csv.DictReader(line for line in raw.decode().splitlines() if not line.startswith("# ")))
    result={tuple(row[key] for key in keys):float(row["value"]) for row in rows}
    assert len(result)==len(rows)
    return result


def test_new_optionlet_and_foreign_irs_cross_product_xva(original_sources,tmp_path):
    candidate=_mixed_stage(original_sources,tmp_path/"candidate")
    shutil.copytree(tmp_path/"candidate",tmp_path/"native")
    native=tmp_path/"native/Examples/Case"
    assert _raw_hashes(candidate)==_raw_hashes(native)
    result=_execute(candidate)
    assert result.returncode==0,result.stdout+result.stderr
    expected=_execute(native,native=True)
    assert expected.returncode==0,expected.stdout+expected.stderr
    assert _raw_hashes(candidate)==_raw_hashes(native)
    npv=_rows(candidate,"npv.csv",("#TradeId",))
    assert npv==_rows(native,"npv.csv",("#TradeId",))
    assert set(npv)=={("Option-Cap",),("Option-Floor",),("Hedge-GBP",)}
    assert npv[("Option-Cap",)]["NettingSet"]==npv[("Hedge-GBP",)]["NettingSet"]=="CPTY_A"
    assert npv[("Option-Floor",)]["NettingSet"]=="CPTY_B"
    flows,_=_matching_cells(candidate,native,"flows.csv",FLOW_KEYS,{**FLOW_TOL,
        "PresentValue":1e-7,"PresentValue(Base)":1e-7})
    assert len(flows)==64
    for filename,count in (("rawcube.csv",15555),("netcube.csv",10370)):
        rows,_=_matching_cells(candidate,native,filename,("#Id","DateIndex","Sample","Depth"),{"Value":.000101})
        assert len(rows)==count
    xva=_rows(candidate,"xva.csv",("#TradeId","NettingSetId"))
    assert len(xva)==5 and xva==_rows(native,"xva.csv",("#TradeId","NettingSetId"))
    # Genuine cross-product offset: aggregated CPTY_A CVA isn't the sum of
    # its standalone cap and GBP IRS CVAs.
    assert float(xva[("","CPTY_A")]["CVA"]) < sum(float(xva[(trade,"CPTY_A")]["CVA"])
                                                for trade in ("Option-Cap","Hedge-GBP"))
    for identifier in ("CPTY_A","CPTY_B","Hedge-GBP","Option-Cap","Option-Floor"):
        group="nettingset" if identifier.startswith("CPTY") else "trade"
        rows,_=_matching_cells(candidate,native,f"exposure_{group}_{identifier}.csv",("Date",),
            {key:.010001 for key in ("EPE","ENE","PFE","ExpectedCollateral","TimeWeightedBaselEPE","TimeWeightedBaselEEPE")})
        assert len(rows)==82
    keys=("#id","date","sample","depth")
    a,b=(_stored_values(case,"cube.csv.gz",keys) for case in (candidate,native))
    # Deep out-of-money Gaussian tails can underflow to zero in either
    # serializer. Permit at most the two previously observed subnormal keys,
    # require every symmetric-difference value to be truly subnormal, and
    # compare ALL values on the union of the keys. Do not pin side-specific
    # row counts: whether the subnormal survives serialization is platform
    # dependent, while the economic gate is the union comparison below.
    differing=set(a)^set(b)
    assert len(differing)<=2
    assert all(abs(a.get(key,b.get(key,0)))<1e-40 for key in differing)
    assert max(abs(a.get(key,0)-b.get(key,0)) for key in set(a)|set(b))<3e-11
    keys=("#date","sample","key")
    a,b=(_stored_values(case,"scenariodata.csv.gz",keys) for case in (candidate,native))
    assert len(a)==len(b)==25920 and a.keys()==b.keys()
    assert max(abs(a[key]-b[key]) for key in a)<=1.1e-10
    receipt=json.loads((candidate/"Output/ingot_original_report_manifest.json").read_text())
    assert receipt["complete"]
    assert {"npv.csv","flows.csv","rawcube.csv","netcube.csv","cube.csv.gz",
            "scenariodata.csv.gz","xva.csv"}<=set(receipt["computed_report_files"])


def test_direct_lognormal_raw_case_is_pinned_closed_but_native_valid(original_sources,tmp_path):
    candidate=_mixed_stage(original_sources,tmp_path/"candidate")
    _direct_lognormal_optionlets(candidate)
    shutil.copytree(tmp_path/"candidate",tmp_path/"native")
    native=tmp_path/"native/Examples/Case"
    assert _raw_hashes(candidate)==_raw_hashes(native)
    actual=_execute(candidate)
    expected=_execute(native,native=True)
    # The supported reporter must preserve its pinned-source gate when this
    # experimental raw configuration changes both source input files.
    assert actual.returncode != 0
    assert "curveconfig differs from pinned Exposure source" in actual.stdout+actual.stderr
    receipt=json.loads((candidate/"Output/ingot_original_report_manifest.json").read_text())
    assert not receipt["complete"] and not receipt["computed_report_files"]
    assert expected.returncode==0,expected.stdout+expected.stderr
    assert {"npv.csv","flows.csv","rawcube.csv","xva.csv"} <= {
        p.name for p in (native/"Output").iterdir() if p.is_file()
    }


def test_mixed_capfloor_irs_rejects_non_at_par_curve_source(original_sources,tmp_path):
    case=_mixed_stage(original_sources,tmp_path/"changed")
    entrypoint=case/"Input/ore.xml"
    tree=ET.parse(entrypoint)
    ET.SubElement(tree.getroot().find("Setup"),"Parameter",name="useAtParCouponsCurves").text="N"
    tree.write(entrypoint)
    result=_execute(case)
    assert result.returncode!=0
    assert "useAtParCouponsCurves=N" in result.stdout+result.stderr
    assert not (case/"Output/npv.csv").exists()
    receipt=json.loads((case/"Output/ingot_original_report_manifest.json").read_text())
    assert not receipt["complete"] and receipt["computed_report_files"]==[]


def test_mixed_capfloor_implied_today_discards_raw_today_fixing(original_sources,tmp_path):
    """CSVLoader drops supplied today's fixing under implyTodaysFixings=Y."""
    candidate=_mixed_stage(original_sources,tmp_path/"candidate")
    entrypoint=candidate/"Input/ore.xml"
    tree=ET.parse(entrypoint)
    _set(tree.getroot(),"Setup/Parameter[@name='implyTodaysFixings']","Y")
    tree.write(entrypoint)
    path=candidate.parent/"Input/fixings_20160205.txt"
    old=path.read_text()
    assert not any(line.split()[:2]==["2016-02-05","USD-LIBOR-3M"] for line in old.splitlines())
    # A genuine changed raw observation, well in the money for the short cap;
    # no changes to the source model, curve quotes, schedules or scenario grid.
    path.write_text(old.rstrip()+"\n2016-02-05 USD-LIBOR-3M 0.04\n")
    shutil.copytree(tmp_path/"candidate",tmp_path/"native")
    native=tmp_path/"native/Examples/Case"
    assert _raw_hashes(candidate)==_raw_hashes(native)
    actual=_execute(candidate); expected=_execute(native,native=True)
    assert actual.returncode==expected.returncode==0,(actual.stdout,expected.stdout)
    assert _raw_hashes(candidate)==_raw_hashes(native)
    ordinary=_rows(candidate,"flows.csv",FLOW_KEYS)
    expected_fixing = "0.0079610000"
    assert ordinary[("Option-Cap","0","1")]["fixingValue"]==expected_fixing
    assert ordinary[("Option-Floor","0","1")]["fixingValue"]==expected_fixing
    assert _rows(candidate,"npv.csv",("#TradeId",))==_rows(native,"npv.csv",("#TradeId",))
    rows,_=_matching_cells(candidate,native,"rawcube.csv",("#Id","DateIndex","Sample","Depth"),{"Value":.000101})
    assert len(rows)==15555
    assert _rows(candidate,"xva.csv",("#TradeId","NettingSetId"))==_rows(native,"xva.csv",("#TradeId","NettingSetId"))
    assert json.loads((candidate/"Output/ingot_original_report_manifest.json").read_text())["complete"]


def test_mixed_capfloor_loaded_today_requires_fixing_aware_calibration(original_sources,tmp_path):
    """Native accepts a changed observed fixing, while the bounded lane rejects it.

    A moderately changed observation (not the deliberately extreme ignored-Y
    observation) also changes native curve/volatility helper calibration.
    Do not publish otherwise plausible XVA from an unmodified curve closure.
    """
    candidate=_mixed_stage(original_sources,tmp_path/"candidate")
    entrypoint=candidate/"Input/ore.xml"
    tree=ET.parse(entrypoint)
    _set(tree.getroot(),"Setup/Parameter[@name='implyTodaysFixings']","N")
    tree.write(entrypoint)
    path=candidate.parent/"Input/fixings_20160205.txt"
    old=path.read_text()
    assert not any(line.split()[:2]==["2016-02-05","USD-LIBOR-3M"] for line in old.splitlines())
    path.write_text(old.rstrip()+"\n2016-02-05 USD-LIBOR-3M 0.0085\n")
    shutil.copytree(tmp_path/"candidate",tmp_path/"native")
    native=tmp_path/"native/Examples/Case"
    assert _raw_hashes(candidate)==_raw_hashes(native)
    actual=_execute(candidate); expected=_execute(native,native=True)
    assert expected.returncode==0,expected.stdout+expected.stderr
    assert len(_rows(native,"npv.csv",("#TradeId",)))==3
    assert len(_rows(native,"xva.csv",("#TradeId","NettingSetId")))==5
    assert _rows(native,"flows.csv",FLOW_KEYS)[("Option-Cap","0","1")]["fixingValue"]=="0.0085000000"
    assert _raw_hashes(candidate)==_raw_hashes(native)
    assert actual.returncode!=0 and "fixing-aware calibration" in actual.stdout+actual.stderr
    assert not (candidate/"Output/npv.csv").exists() and not (candidate/"Output/rawcube.csv").exists()
    receipt=json.loads((candidate/"Output/ingot_original_report_manifest.json").read_text())
    assert not receipt["complete"] and receipt["computed_report_files"]==[]
