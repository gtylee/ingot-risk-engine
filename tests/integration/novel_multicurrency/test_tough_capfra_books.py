"""Larger five-currency optionlet and FRA/OIS portfolios against fresh native ORE."""
from __future__ import annotations

from collections import defaultdict
from xml.etree import ElementTree as ET
import csv
import gzip
import json
import os
import shutil

import numpy as np
import pytest

from .cases import original_sources, _execute, _matching_cells, _raw_hashes, _rows, FLOW_KEYS, FLOW_TOL
from .tough_capfra_cases import stage_capfra

pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
    reason="five-currency stress portfolios require a fresh separate native oracle")
SAMPLES=128
DATES=82
DENSE=(DATES-1)*SAMPLES+1


def _pair(source,tmp_path,kind,*,stretch=False, raw_asof_fixing=None):
    a,trades=stage_capfra(source,tmp_path/"ingot",kind,stretch=stretch,samples=SAMPLES)
    if raw_asof_fixing is not None:
        ore=a/"Input/ore.xml"
        root=ET.parse(ore)
        root.find("./Setup/Parameter[@name='implyTodaysFixings']").text="Y"
        fixing_path=(ore.parent/root.findtext("./Setup/Parameter[@name='fixingDataFile']")).resolve()
        with fixing_path.open("a") as stream:
            stream.write("\n"+raw_asof_fixing+"\n")
        root.write(ore)
    shutil.copytree(tmp_path/"ingot",tmp_path/"native")
    b=tmp_path/"native/Examples/Case"
    hashes=_raw_hashes(a)
    assert hashes==_raw_hashes(b)
    run=_execute(a);native=_execute(b,native=True)
    assert native.returncode==0,native.stdout+native.stderr
    assert {row[0] for row in _rows(b,"npv.csv",("#TradeId",))}=={t.get("id") for t in trades}
    # ORE can exit zero after failed analytics. Verify every native trade,
    # source grid, net and requested XVA result instead of trusting code 0.
    assert len(_rows(b,"xva.csv",("#TradeId","NettingSetId")))==len(trades)+3
    assert _raw_hashes(a)==_raw_hashes(b)==hashes
    return a,b,run,trades


def _float32_step(value):
    return abs(float(np.spacing(np.float32(value))))


def _dense_cube(case,filename):
    rows={}
    with (case/"Output"/filename).open() as stream:
        reader=csv.DictReader(stream)
        assert reader.fieldnames==["#Id","NettingSet","DateIndex","Date","Sample","Depth","Value"]
        for row in reader:
            key=tuple(row[k] for k in ("#Id","DateIndex","Sample","Depth"))
            assert key not in rows
            rows[key]=(row["NettingSet"],row["Date"],float(row["Value"]))
    return rows


def _stored_values(case,filename,keys):
    raw=(case/"Output"/filename).read_bytes()
    if raw[:2]==b"\x1f\x8b":raw=gzip.decompress(raw)
    rows=list(csv.DictReader(line for line in raw.decode().splitlines() if not line.startswith("# ")))
    keyed={tuple(row[key] for key in keys):float(row["value"]) for row in rows}
    assert len(keyed)==len(rows)
    return keyed


def _common_parity(a,b,trades):
    ids={t.get("id") for t in trades}
    npvs,_=_matching_cells(a,b,"npv.csv",("#TradeId",),{"NPV":2.1e-6,"NPV(Base)":2.1e-6})
    assert len(npvs)==len(trades)
    currencies={row["NpvCurrency"] for row in npvs.values()}
    assert currencies=={"EUR","USD","GBP","CHF","JPY"}
    flows,_=_matching_cells(a,b,"flows.csv",FLOW_KEYS,{**FLOW_TOL,"Coupon":1.1e-10,
        "PresentValue":1e-6,"PresentValue(Base)":1e-6,
        "CapVolatility":1.1e-10,"FloorVolatility":1.1e-10})
    got,want=_dense_cube(a,"rawcube.csv"),_dense_cube(b,"rawcube.csv")
    assert got.keys()==want.keys() and len(got)==len(ids)*DENSE
    # Bound each difference by one native float32 ULP plus CSV precision.
    # This is stricter than a flat tolerance on the largest notional.
    by_net=defaultdict(float)
    max_raw=0.
    for k,(net,day,value) in want.items():
        actual=got[k]
        assert actual[:2]==(net,day)
        bound=max(.000101,_float32_step(value)+.000101)
        delta=abs(actual[2]-value);max_raw=max(max_raw,delta)
        assert delta<=bound,(k,value,actual[2],bound)
        by_net[(net,*k[1:])]+=bound
    got,want=_dense_cube(a,"netcube.csv"),_dense_cube(b,"netcube.csv")
    assert got.keys()==want.keys() and len(got)==3*DENSE
    # Near-offset nets may have much smaller values than the individual
    # stored trade marks. Preserve a constituent rounding budget, not a
    # relative tolerance on the (possibly near-zero) net amount.
    max_net=0.
    for k,(net,day,value) in want.items():
        actual=got[k]
        assert actual[:2]==(net,day)
        delta=abs(actual[2]-value);max_net=max(max_net,delta)
        assert delta<=by_net[k]+_float32_step(value)+.000101
    xva,_=_matching_cells(a,b,"xva.csv",("#TradeId","NettingSetId"),{})
    assert len(xva)==len(ids)+3
    assert any(float(row["CVA"])<sum(float(t["CVA"]) for (tid,net),t in xva.items() if tid and net==key[1])
               for key,row in xva.items() if key[0]=="")
    for identifier in sorted(ids|{"CPTY_A","CPTY_B","CPTY_C"}):
        net=identifier.startswith("CPTY_")
        name=f"exposure_{'nettingset' if net else 'trade'}_{identifier}.csv"
        tol=.010001 if net else 1.000001
        rows,_=_matching_cells(a,b,name,("Date",),{field:tol for field in (
            "EPE","ENE","PFE","ExpectedCollateral","TimeWeightedBaselEPE","TimeWeightedBaselEEPE")})
        assert len(rows)==DATES
    keys=("#id","date","sample","depth")
    got,want=(_stored_values(case,"cube.csv.gz",keys) for case in (a,b))
    assert all(abs(got.get(k,want.get(k,0)))<1e-40 for k in set(got)^set(want))
    for k in set(got)|set(want):
        value=want.get(k,0.);actual=got.get(k,0.)
        assert abs(actual-value)<=max(1e-9,_float32_step(value))+abs(value)*1e-8,(k,value,actual)
    keys=("#date","sample","key")
    got,want=(_stored_values(case,"scenariodata.csv.gz",keys) for case in (a,b))
    assert len(got)==len(want)==51840 and got.keys()==want.keys()
    assert max(abs(got[k]-want[k]) for k in got)<=1.1e-10
    receipt=json.loads((a/"Output/ingot_original_report_manifest.json").read_text())
    assert receipt["complete"]
    print(f"{len(ids)}-trade source book: {len(flows)} flows, max raw/net mark differences {max_raw:g}/{max_net:g}")
    return len(flows)


def test_tough_five_currency_fra_average_overnight_book(original_sources,tmp_path):
    a,b,run,trades=_pair(original_sources,tmp_path,"fra")
    assert run.returncode==0,run.stdout+run.stderr
    assert len(trades)==12
    assert _common_parity(a,b,trades)==140


def test_tough_three_optionlet_surfaces_five_irs_currencies(original_sources,tmp_path):
    a,b,run,trades=_pair(original_sources,tmp_path,"capfloor")
    assert run.returncode==0,run.stdout+run.stderr
    assert len(trades)==14
    assert _common_parity(a,b,trades)==335


@pytest.mark.parametrize("stretch", ["calendar", "daycount"])
def test_tough_native_calendar_and_daycount_aliases(original_sources,tmp_path,stretch):
    """Native-valid JP/A365 source aliases must now price without editing inputs."""
    a,b,run,trades=_pair(original_sources,tmp_path,"capfloor",stretch=stretch)
    assert run.returncode==0,run.stdout+run.stderr
    assert len(trades)==14
    assert _common_parity(a,b,trades)==335


def test_tough_native_mixed_seasoned_collar(original_sources,tmp_path):
    a,b,run,trades=_pair(original_sources,tmp_path,"capfloor",stretch="collar")
    assert run.returncode==0,run.stdout+run.stderr
    assert len(trades)==15
    assert _common_parity(a,b,trades)==360


def test_tough_native_compounded_overnight_book(original_sources,tmp_path):
    """Ordinary and path reports use the native compounded, not average, rate."""
    a,b,run,trades=_pair(original_sources,tmp_path,"fra",stretch=True)
    assert run.returncode==0,run.stdout+run.stderr
    assert len(trades)==13
    assert _common_parity(a,b,trades)==176



def test_compounded_source_loader_ignores_raw_today_when_configured(original_sources,tmp_path):
    a,b,run,trades=_pair(original_sources,tmp_path,"fra",stretch=True,
                         raw_asof_fixing="20160205 USD-FedFunds .04")
    assert run.returncode==0,run.stdout+run.stderr
    assert _common_parity(a,b,trades)==176
