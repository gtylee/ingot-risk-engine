"""Unsecured heterogeneous common-market proof, independent fresh native oracle."""
from __future__ import annotations

import csv
import os
import json
import shutil
from time import monotonic
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from ingot.adapters.report_inputs.exposure_ccs_xva_source import build_selected_ccs_credit
from ingot.adapters.report_inputs.exposure_linear_xva_source_binding import _source_binding
from ingot.adapters.scenario_inputs.exposure_heterogeneous_marks import price_exposure_heterogeneous_marks
from ingot.adapters.scenario_inputs.exposure_linear_calibrated import build_exposure_linear_calibrated_run
from ingot.exposure import (
    CreditInputs, NettingAssignments, TradeMarkCube, aggregate_exposures,
    compute_cva_dva, deflate_marks, numeraire_paths_from_scenario,
)
from .cases import original_sources, _stage, _forward, _execute, _raw_hashes
from .tough_capfra_cases import optionlet_book, fra_book
from .tough_cases import tough_book

pytestmark=pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE")!="1",
    reason="fresh native heterogeneous portfolio proof is opt-in")


def _rows(case,name,keys):
    with (case/"Output"/name).open() as stream:
        rows=list(csv.DictReader(stream))
    data={tuple(row[key] for key in keys):row for row in rows}
    assert len(data)==len(rows)
    return data


def _limit(value):
    return abs(float(np.spacing(np.float32(value))))+.000101


def _prepare_book(original_sources,tmp_path,*,additional_results=False,money_market=False,cross_currency=False):
    # Two term IRS currencies, cap and already-seasoned collar, two opposing
    # forwards. Product order interleaves families; multiple nets hold >1 family.
    book={node.get("id"):node for node in optionlet_book(original_sources,stretch="collar")}
    fx=ET.parse(original_sources/"Exposure/Input/portfolio_fx.xml").getroot().find("Trade[@id='FXFWD_EURUSD_10Y']")
    trades=(book["H-EUR"],
            _forward(fx,"FX-Hedge-A","CPTY_A",("EUR",950_000),("USD",1_080_000),"2020-08-09"),
            book["O-USD-Collar"],book["H-USD"],
            _forward(fx,"FX-Hedge-B","CPTY_B",("USD",820_000),("EUR",735_000),"2021-08-09"),
            book["O-USD-Cap-Long"])
    if money_market:
        money={node.get("id"):node for node in fra_book(original_sources,stretch=True)}
        trades+=tuple(money[key] for key in ("F-EUR-Long","A-USD-Pay","A-USD-Compounded"))
    if cross_currency:
        funding={node.get("id"):node for node in tough_book(original_sources,
            multiple_netting_sets=True,include_non_usd_ccs=True)}
        trades+=tuple(funding[key] for key in ("Funding-USD-01","Funding-USD-02","Funding-GBP-03"))
        local=funding["Treasury-GBP-Pay"]
        for leg in local.findall("SwapData/LegData"):
            leg.find("ScheduleData/Rules/Calendar").text="TARGET"
            leg.find("ScheduleData/Rules/StartDate").text="20160505"
            leg.find("ScheduleData/Rules/EndDate").text="20220505"
            if leg.findtext("LegType")=="Floating":
                leg.find("FloatingLegData/FixingDays").text="0"
        trades=tuple(local if node.get("id")=="H-USD" else node for node in trades)
    case=_stage(original_sources,tmp_path/"ingot","capfloor",trades,
        analytics=("npv","cashflow","simulation","xva"),seed=911)
    simulation=case/"Input/simulation.xml";tree=ET.parse(simulation)
    tree.find("./Parameters/Samples").text="16";tree.write(simulation)
    ore=case/"Input/ore.xml";tree=ET.parse(ore)
    a=tree.find("./Analytics/Analytic[@type='npv']/Parameter[@name='additionalResults']")
    if a is not None:a.text="Y" if additional_results else "N"
    tree.write(ore)
    shutil.copytree(tmp_path/"ingot",tmp_path/"native")
    native=tmp_path/"native/Examples/Case"
    digest=_raw_hashes(case);assert digest==_raw_hashes(native)
    return case,native,trades,digest


def test_common_heterogeneous_unsecured_source_marks_and_credit(original_sources,tmp_path):
    case,native,trades,digest=_prepare_book(original_sources,tmp_path)
    ore=case/"Input/ore.xml"
    # Candidate first, with no oracle output/runtime data and one source
    # market, path calibration and pricing object for every component.
    start=monotonic()
    run=build_exposure_linear_calibrated_run(ore)
    marks=price_exposure_heterogeneous_marks(run)
    assert tuple(marks)==tuple(trade.get("id") for trade in trades)
    assert len(marks)==6
    params,bindings,expired,counterparties,*_ = _source_binding(run)
    assert not expired and len(counterparties)==3
    paths=run.calibrated_run.generated_paths.scenarios
    assert marks.identity==paths.identity and marks.model_spec_fingerprint==paths.model_spec_fingerprint
    ids=tuple(sorted(marks));dates=paths.grid.calendar_dates
    cube=TradeMarkCube(ids,dates,np.stack([marks[key].T for key in ids]),
        paths.base_currency,paths.grid.model_clock,paths.path_ids,paths.identity)
    raw=deflate_marks(cube,numeraire_paths_from_scenario(paths,paths.measure_currency))
    from dataclasses import replace
    stored=replace(raw,values=np.asarray(raw.values,dtype=np.float32))
    net=NettingAssignments(ids,tuple(bindings[key][0] for key in ids))
    profiles=aggregate_exposures(stored,net,quantile=float(params.get("quantile","0.95")))
    trade_profiles=aggregate_exposures(stored,NettingAssignments(ids,ids),quantile=float(params.get("quantile","0.95")))
    own=params.get("dvaName","")
    obligors=tuple(sorted({*counterparties.values(), *([own] if own else [])}))
    survival,recovery,refs,source_digest=build_selected_ccs_credit(
        run.assembly, obligors, dates, market_role="pricing")
    def credit(cp):
        ref=refs[cp];own_ref=refs.get(own)
        return CreditInputs(dates,survival[ref],
            survival[own_ref] if own_ref else (1.,)*len(dates),
            recovery[ref],recovery[own_ref] if own_ref else 0.,
            paths.grid.model_clock,source_digest)
    net_credit={ns:credit(cp) for ns,cp in counterparties.items()}
    xva={(tid,bindings[tid][0]):compute_cva_dva(profile,net_credit[bindings[tid][0]])
            for tid,profile in trade_profiles.items()}
    xva.update({("",ns):compute_cva_dva(profile,net_credit[ns]) for ns,profile in profiles.items()})
    print(f"one calibrated heterogeneous mark and credit run {monotonic()-start:.3f}s")
    assert not (case/"Output").exists()

    reference=_execute(native,native=True)
    assert reference.returncode==0,reference.stdout+reference.stderr
    assert digest==_raw_hashes(case)==_raw_hashes(native)
    assert set(_rows(native,"npv.csv",("#TradeId",)))=={(key,) for key in ids}
    expected=_rows(native,"rawcube.csv",("#Id","DateIndex","Sample","Depth"))
    assert len(expected)==len(ids)*(81*16+1)
    residual=0.
    stored_values=np.asarray(stored.values)
    for (tid,day,sample,depth),row in expected.items():
        i,j,k=ids.index(tid),int(day),max(0,int(sample)-1)
        assert row["Date"]==dates[j].isoformat() and depth=="0"
        want=float(row["Value"])
        got=float(stored_values[i,k,j])
        residual=max(residual,abs(want-got))
        assert abs(want-got)<=_limit(want),(tid,day,sample,got,want)
    expected_net=_rows(native,"netcube.csv",("#Id","DateIndex","Sample","Depth"))
    assert len(expected_net)==len(counterparties)*(81*16+1)
    for (ns,day,sample,depth),row in expected_net.items():
        j,k=int(day),max(0,int(sample)-1)
        constituents=[float(stored_values[i,k,j]) for i,tid in enumerate(ids) if bindings[tid][0]==ns]
        want=float(row["Value"])
        assert abs(sum(constituents)-want)<=sum(_limit(value) for value in constituents)+_limit(want)
    expected_xva=_rows(native,"xva.csv",("#TradeId","NettingSetId"))
    assert set(expected_xva)==set(xva)
    for key,value in xva.items():
        assert round(value.cva,2)==float(expected_xva[key]["CVA"])
        assert round(value.dva,2)==float(expected_xva[key]["DVA"])
    print(f"{len(expected)} raw marks max residual {residual:g}; {len(xva)} native XVA rows exact")


@pytest.mark.parametrize(("money_market","cross_currency"),[(False,False),(True,False),(True,True)],
    ids=("rates-fx-optionlets","plus-fra-overnight","plus-cross-currency"))
def test_common_heterogeneous_actual_original_cli(original_sources,tmp_path,money_market,cross_currency):
    from .cases import FLOW_KEYS,FLOW_TOL,_matching_cells
    from .test_tough_capfra_books import _stored_values
    case,native,trades,digest=_prepare_book(original_sources,tmp_path,money_market=money_market,cross_currency=cross_currency)
    ids={t.get("id") for t in trades}
    a,b=_execute(case),_execute(native,native=True)
    assert a.returncode==0,a.stdout+a.stderr
    assert b.returncode==0,b.stdout+b.stderr
    assert digest==_raw_hashes(case)==_raw_hashes(native)
    npvs,_=_matching_cells(case,native,"npv.csv",("#TradeId",),{"NPV":2.1e-6,"NPV(Base)":2.1e-6})
    assert set(npvs)=={(key,) for key in ids}
    flows,_=_matching_cells(case,native,"flows.csv",FLOW_KEYS,{**FLOW_TOL,
        "Coupon":1.1e-10,"PresentValue":1e-6,"PresentValue(Base)":1e-6,
        "CapVolatility":1.1e-10,"FloorVolatility":1.1e-10})
    assert len(flows)>=139 and all(key[0] in ids for key in flows)
    assert {key[0] for key in flows}==ids
    if cross_currency:
        for identifier in ("Funding-GBP-03","Treasury-GBP-Pay"):
            holiday=[r for r in flows.values() if r["#TradeId"]==identifier
                and r["Currency"]=="GBP" and r["AccrualStartDate"]=="2018-05-07"
                and r["fixingDate"]!="#N/A"]
            assert len(holiday)==1 and holiday[0]["fixingDate"]=="2018-05-04"
    keys=("#Id","DateIndex","Sample","Depth")
    raw,reference=(_rows(c,"rawcube.csv",keys) for c in (case,native))
    assert raw.keys()==reference.keys() and len(raw)==len(ids)*(81*16+1)
    from collections import defaultdict
    budget=defaultdict(float)
    for key,row in reference.items():
        actual=raw[key]
        assert (actual["Date"],actual["NettingSet"])==(row["Date"],row["NettingSet"])
        want=float(row["Value"]);got=float(actual["Value"])
        assert abs(want-got)<=_limit(want)
        budget[(row["NettingSet"],*key[1:])]+=_limit(want)
    nets,netref=(_rows(c,"netcube.csv",keys) for c in (case,native))
    assert nets.keys()==netref.keys() and len(nets)==3*(81*16+1)
    for key,row in netref.items():
        actual=nets[key]
        assert actual["Date"]==row["Date"]
        want=float(row["Value"]);got=float(actual["Value"])
        assert abs(want-got)<=budget[key]+_limit(want)
    xva,_=_matching_cells(case,native,"xva.csv",("#TradeId","NettingSetId"),{})
    assert len(xva)==len(ids)+3
    for identifier in sorted(ids|{"CPTY_A","CPTY_B","CPTY_C"}):
        net=identifier.startswith("CPTY_");name=f"exposure_{'nettingset' if net else 'trade'}_{identifier}.csv"
        tol=.010001 if net else 1.000001
        rows,_=_matching_cells(case,native,name,("Date",),{field:tol for field in (
            "EPE","ENE","PFE","ExpectedCollateral","BaselEE","TimeWeightedBaselEPE","TimeWeightedBaselEEPE")})
        assert len(rows)==82
    keys=("#id","date","sample","depth")
    stored,storedref=(_stored_values(c,"cube.csv.gz",keys) for c in (case,native))
    assert all(abs(stored.get(k,storedref.get(k,0)))<1e-40 for k in set(stored)^set(storedref))
    for key in set(stored)|set(storedref):
        want=storedref.get(key,0.);got=stored.get(key,0.)
        assert abs(want-got)<=max(1e-9,_limit(want)-.000101)+abs(want)*1e-8
    keys=("#date","sample","key")
    scenarios,scenref=(_stored_values(c,"scenariodata.csv.gz",keys) for c in (case,native))
    assert scenarios.keys()==scenref.keys() and len(scenarios)==6480
    assert max(abs(scenarios[key]-scenref[key]) for key in scenarios)<=1.1e-10
    for ns in ("CPTY_A","CPTY_B","CPTY_C"):
        for name in (f"cva_sensitivity_nettingset_{ns}.csv",f"colva_nettingset_{ns}.csv"):
            assert (case/"Output"/name).read_bytes()==(native/"Output"/name).read_bytes()
    manifest=json.loads((case/"Output/ingot_original_report_manifest.json").read_text())
    assert manifest["complete"] and manifest["capability"]=="exposure_linear_lgm_original"
    assert set(manifest["computed_report_files"])=={
        p.name for p in (case/"Output").iterdir() if p.name not in {"ingot_original_report_manifest.json","log.txt"}}
    print(f"actual heterogeneous CLI: {len(npvs)} NPVs, {len(flows)} flows, {len(raw)} trade marks, {len(xva)} XVA rows")


def test_heterogeneous_cli_additional_results_request_remains_explicitly_incomplete(original_sources,tmp_path):
    case,_,_,digest=_prepare_book(original_sources,tmp_path,additional_results=True)
    result=_execute(case)
    assert result.returncode==255,result.stdout+result.stderr
    report=case/"Output"
    manifest=json.loads((report/"ingot_original_report_manifest.json").read_text())
    assert not manifest["complete"] and manifest["error"] is None
    statuses={row["name"]:row for row in manifest["artifacts"]}
    assert statuses["additional_results"]["status"]=="UNSUPPORTED"
    assert not statuses["additional_results"]["output_files"]
    assert not (report/"additional_results.csv").exists()
    assert statuses["npv"]["status"]==statuses["cashflow"]["status"]=="COMPLETE"
    for analytic in ("simulation","xva"):
        items=[row for row in manifest["artifacts"] if row["analytic"]==analytic and row["requested"]]
        assert items and all(row["status"]=="COMPLETE" for row in items)
    assert _raw_hashes(case)==digest
