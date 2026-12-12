"""Actual source flag mutations cannot publish uncalculated XVA zero columns."""
from __future__ import annotations

import json
import os
import shutil
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.report_inputs.exposure_linear_xva_controls import FUNDING_FIELDS
from .cases import original_sources,_stage,_execute,_raw_hashes,_matching_cells
from .test_heterogeneous_marks import _prepare_book
from .tough_capfra_cases import fra_book

pytestmark=pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE")!="1",
    reason="actual source CLI adjustment gate is opt-in")


@pytest.mark.parametrize("control,reason",[
    ("mva","mva"),("kva","kva"),("dim","dim"),
    ("fva","requires at least one configured funding curve"),("dva","selected own-credit"),
    ("ApplyInitialMargin","ApplyInitialMargin"),("useDoublePrecisionCubes","useDoublePrecisionCubes"),
])
def test_unsupported_requested_xva_control_cannot_complete_cli(original_sources,tmp_path,control,reason):
    case,_,_,_=_prepare_book(original_sources,tmp_path)
    if control=="ApplyInitialMargin":
        path=case/"Input/netting.xml"
        tree=ET.parse(path)
        csa=tree.find(".//NettingSet[NettingSetId='CPTY_A']/CSADetails")
        assert csa is not None
        ET.SubElement(csa,"ApplyInitialMargin").text="true"
    else:
        path=case/"Input/ore.xml";tree=ET.parse(path)
        xva=tree.find("./Analytics/Analytic[@type='xva']")
        value=xva.find(f"Parameter[@name='{control}']")
        if value is None:value=ET.SubElement(xva,"Parameter",name=control)
        value.text="Y"
    tree.write(path)
    digest=_raw_hashes(case)
    result=_execute(case)
    assert result.returncode==255 and reason in result.stdout+result.stderr
    report=case/"Output"
    manifest=json.loads((report/"ingot_original_report_manifest.json").read_text())
    assert not manifest["complete"] and not manifest["computed_report_files"]
    assert not (report/"xva.csv").exists() and not (report/"rawcube.csv").exists()
    assert _raw_hashes(case)==digest


def test_named_dva_and_fva_requested_fields_are_genuinely_computed(original_sources,tmp_path):
    book={node.get("id"):node for node in fra_book(original_sources)}
    trades=tuple(book[key] for key in ("F-EUR-Long","F-USD-3M","A-USD-Pay","A-EUR-Pay"))
    case=_stage(original_sources,tmp_path/"ingot","fra",trades,
        analytics=("npv","cashflow","simulation","xva"),seed=829)
    sim=case/"Input/simulation.xml"
    tree=ET.parse(sim);tree.find("./Parameters/Samples").text="16";tree.write(sim)
    ore=case/"Input/ore.xml"
    tree=ET.parse(ore);xva=tree.find("./Analytics/Analytic[@type='xva']")
    for name in ("dva","fva"):
        xva.find(f"Parameter[@name='{name}']").text="Y"
    tree.write(ore)
    shutil.copytree(tmp_path/"ingot",tmp_path/"native")
    native=tmp_path/"native/Examples/Case"
    hashes=_raw_hashes(case);assert hashes==_raw_hashes(native)
    a,b=_execute(case),_execute(native,native=True)
    assert a.returncode==b.returncode==0,a.stdout+a.stderr+b.stdout+b.stderr
    rows,_=_matching_cells(case,native,"xva.csv",("#TradeId","NettingSetId"),{})
    assert len(rows)==6
    assert any(abs(float(row["DVA"]))>0 for row in rows.values())
    assert all(any(abs(float(row[field]))>0 for row in rows.values()) for field in FUNDING_FIELDS)
    manifest=json.loads((case/"Output/ingot_original_report_manifest.json").read_text())
    scope=next(item for item in manifest["artifacts"] if item["name"]=="simulation_scope")
    assert manifest["complete"]
    assert scope["requested_adjustments"]==["CVA","DVA","FVA"]
    assert set(scope["computed_adjustments"])=={"CVA","DVA",*FUNDING_FIELDS}
    assert _raw_hashes(case)==_raw_hashes(native)==hashes
