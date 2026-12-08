"""Named native credit adjustments and source fixing policy are never silently ignored."""
from __future__ import annotations

import json
import os
import shutil
from xml.etree import ElementTree as ET

import pytest

from .cases import original_sources, _stage, _funding, _treasury, _execute, _rows, _raw_hashes, _matching_cells, FLOW_KEYS, FLOW_TOL

pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                                reason="requires independently run native raw-source oracle")


def _case(source, root):
    local=_treasury(source)[0]
    local.set("id","Today-Fixing-IRS")
    return _stage(source,root,"ccs",(*_funding(source),local),
                  analytics=("npv","cashflow","simulation","xva"),seed=137)


def _run_pair(case,tmp_path):
    shutil.copytree(tmp_path/"candidate",tmp_path/"native")
    native=tmp_path/"native/Examples/Case"
    hashes=_raw_hashes(case)
    assert hashes==_raw_hashes(native)
    actual=_execute(case)
    ref=_execute(native,native=True)
    assert ref.returncode==0,ref.stdout+ref.stderr
    assert _raw_hashes(case)==_raw_hashes(native)==hashes
    return actual,native


def _assert_no_xva(case, result, reason):
    assert result.returncode==255,result.stdout+result.stderr
    receipt=json.loads((case/"Output/ingot_original_report_manifest.json").read_text())
    assert receipt["complete"] is False
    assert not (case/"Output/xva.csv").exists()
    assert not (case/"Output/rawcube.csv").exists()
    assert reason in json.dumps(receipt)


@pytest.mark.parametrize("names",[
    {"dvaName":"BANK"},
    {"fvaBorrowingCurve":"BANK_EUR_BORROW","fvaLendingCurve":"BANK_EUR_LEND"},
])
def test_native_name_driven_adjustments_fail_closed(original_sources,tmp_path,names):
    case=_case(original_sources,tmp_path/"candidate")
    config=case/"Input/ore.xml"
    tree=ET.parse(config)
    xva=tree.getroot().find("./Analytics/Analytic[@type='xva']")
    for flag in ("dva","fva"):
        p=xva.find(f"./Parameter[@name='{flag}']")
        if p is None: p=ET.SubElement(xva,"Parameter",name=flag)
        p.text="N"
    for name,value in names.items():
        ET.SubElement(xva,"Parameter",name=name).text=value
    tree.write(config)
    actual,native=_run_pair(case,tmp_path)
    _assert_no_xva(case,actual,"native name-driven adjustments")
    rows=_rows(native,"xva.csv",("#TradeId","NettingSetId"))
    columns=("DVA",) if "dvaName" in names else ("FBA","FCA")
    assert any(abs(float(row[column]))>0 for row in rows.values() for column in columns)


@pytest.mark.parametrize("flag",["Y","N"])
def test_source_same_day_observation_implied_or_unsupported(original_sources,tmp_path,flag):
    case=_case(original_sources,tmp_path/"candidate")
    config=case/"Input/ore.xml"
    tree=ET.parse(config)
    setup=tree.getroot().find("Setup")
    p=setup.find("./Parameter[@name='implyTodaysFixings']")
    if p is None: p=ET.SubElement(setup,"Parameter",name="implyTodaysFixings")
    p.text=flag
    tree.write(config)
    fix=(case/"Input"/setup.findtext("./Parameter[@name='fixingDataFile']")).resolve()
    with fix.open("a") as f:
        f.write("\n20160205 EUR-EURIBOR-6M 0.0085\n")
    actual,native=_run_pair(case,tmp_path)
    if flag=="N":
        _assert_no_xva(case,actual,"fixing-aware calibration")
        assert len(_rows(native,"xva.csv",("#TradeId","NettingSetId")))>0
    else:
        assert actual.returncode==0,actual.stdout+actual.stderr
        _matching_cells(case,native,"npv.csv",("#TradeId",),{"NPV":1.1e-6,"NPV(Base)":1.1e-6})
        _matching_cells(case,native,"flows.csv",FLOW_KEYS,{**FLOW_TOL,
            "PresentValue":1.8e-7,"PresentValue(Base)":1.6e-7,"fixingValue":1.4e-9})
        assert (case/"Output/xva.csv").read_bytes()==(native/"Output/xva.csv").read_bytes()
