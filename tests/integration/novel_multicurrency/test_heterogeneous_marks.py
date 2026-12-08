"""Unsecured heterogeneous common-market proof, independent fresh native oracle."""
from __future__ import annotations

import csv
import os
import shutil
from time import monotonic
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from ingot.adapters.report_inputs.exposure_ccs_xva_source import build_selected_ccs_credit
from ingot.adapters.report_inputs.exposure_linear_lgm_xva import _source_binding
from ingot.adapters.scenario_inputs.exposure_heterogeneous_marks import price_exposure_heterogeneous_marks
from ingot.adapters.scenario_inputs.exposure_linear_calibrated import build_exposure_linear_calibrated_run
from ingot.exposure import (
    CreditInputs, NettingAssignments, TradeMarkCube, aggregate_exposures,
    compute_cva_dva, deflate_marks, numeraire_paths_from_scenario,
)
from .cases import original_sources, _stage, _forward, _execute, _raw_hashes
from .tough_capfra_cases import optionlet_book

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


def test_common_heterogeneous_unsecured_source_marks_and_credit(original_sources,tmp_path):
    # Two term IRS currencies, cap and already-seasoned collar, two opposing
    # forwards. Product order interleaves families; multiple nets hold >1 family.
    book={node.get("id"):node for node in optionlet_book(original_sources,stretch="collar")}
    fx=ET.parse(original_sources/"Exposure/Input/portfolio_fx.xml").getroot().find("Trade[@id='FXFWD_EURUSD_10Y']")
    trades=(book["H-EUR"],
            _forward(fx,"FX-Hedge-A","CPTY_A",("EUR",950_000),("USD",1_080_000),"2020-08-09"),
            book["O-USD-Collar"],book["H-USD"],
            _forward(fx,"FX-Hedge-B","CPTY_B",("USD",820_000),("EUR",735_000),"2021-08-09"),
            book["O-USD-Cap-Long"])
    case=_stage(original_sources,tmp_path/"ingot","capfloor",trades,
        analytics=("npv","cashflow","simulation","xva"),seed=911)
    simulation=case/"Input/simulation.xml";tree=ET.parse(simulation)
    tree.find("./Parameters/Samples").text="16";tree.write(simulation)
    ore=case/"Input/ore.xml";tree=ET.parse(ore)
    a=tree.find("./Analytics/Analytic[@type='npv']/Parameter[@name='additionalResults']")
    if a is not None:a.text="N"
    tree.write(ore)
    shutil.copytree(tmp_path/"ingot",tmp_path/"native")
    native=tmp_path/"native/Examples/Case"
    digest=_raw_hashes(case);assert digest==_raw_hashes(native)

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
    survival,recovery,refs,source_digest=build_selected_ccs_credit(run.assembly,obligors,dates)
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
