"""Check repeated and permuted FRA/OIS contracts on independent fresh native inputs."""
from __future__ import annotations

from copy import deepcopy
import csv
import gzip
from xml.etree import ElementTree as ET
import json
import os
import pytest

from .cases import original_sources,_money_market,_pair,_npv_compare,_matching_cells,_stage,_execute,FLOW_KEYS,FLOW_TOL

pytestmark=pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE")!="1",
    reason="multi-contract FRA evidence requires independent native ORE")


def _cube(case):
    raw=(case/"Output/cube.csv.gz").read_bytes()
    if raw[:2]==b"\x1f\x8b":raw=gzip.decompress(raw)
    rows=list(csv.DictReader(line for line in raw.decode().splitlines() if not line.startswith("# ")))
    values={tuple(row[k] for k in ("#id","date","sample","depth")):float(row["value"]) for row in rows}
    assert len(values)==len(rows)
    return values


def test_raw_permuted_multiple_fras_and_averaged_swaps(original_sources,tmp_path):
    fra,ois=_money_market(original_sources)
    extra_fra=deepcopy(fra);extra_fra.set("id","Second-Advance-FRA")
    extra_fra.find("./ForwardRateAgreementData/LongShort").text="Long"
    extra_fra.find("./ForwardRateAgreementData/Notional").text="6000000"
    another_fra=deepcopy(fra);another_fra.set("id","Third-Advance-FRA")
    another_fra.find("./ForwardRateAgreementData/Notional").text="2500000"
    extra_ois=deepcopy(ois);extra_ois.set("id","Second-Averaged-OIS")
    for amount in extra_ois.findall(".//Notionals/Notional"):
        amount.text="4000000"
    # Deliberately not the previously accepted count or order. All identities
    # are unique; the portfolios independently consume the same raw source.
    trades=(extra_ois,extra_fra,ois,another_fra,fra)
    a,b,run=_pair(tmp_path,original_sources,"fra",trades,
        analytics=("npv","cashflow","simulation","xva"),seed=271)
    assert run.returncode==0,run.stdout+run.stderr
    _npv_compare(a,b)
    flows,_=_matching_cells(a,b,"flows.csv",FLOW_KEYS,FLOW_TOL)
    assert len(flows)==51
    _matching_cells(a,b,"xva.csv",("#TradeId","NettingSetId"),{})
    aa,bb=_cube(a),_cube(b)
    assert aa==bb and len(aa)==2437
    assert json.loads((a/"Output/ingot_original_report_manifest.json").read_text())["complete"]


def test_raw_pure_fra_portfolio_is_not_shape_gated(original_sources,tmp_path):
    fra,_=_money_market(original_sources)
    a,b,run=_pair(tmp_path,original_sources,"fra",(fra,),
        analytics=("npv","cashflow","simulation","xva"),seed=271)
    assert run.returncode==0,run.stdout+run.stderr
    _npv_compare(a,b)
    _matching_cells(a,b,"flows.csv",FLOW_KEYS,FLOW_TOL)
    _matching_cells(a,b,"xva.csv",("#TradeId","NettingSetId"),{})
    aa,bb=_cube(a),_cube(b)
    assert aa==bb and len(aa)==129
    assert json.loads((a/"Output/ingot_original_report_manifest.json").read_text())["complete"]



@pytest.mark.parametrize("mutation,expected",[
    ("ibor","explicit IborIndex overrides"),
    ("overnight","explicit OvernightIndex overrides"),
    ("fra-envelope","material source ForwardRateAgreement AdditionalFields"),
    ("swap-action","unsupported or duplicate source Swap trade fields"),
])
def test_raw_fra_source_mutations_fail_closed(original_sources,tmp_path,mutation,expected):
    fra,ois=_money_market(original_sources)
    if mutation=="fra-envelope":
        ET.SubElement(fra.find("./Envelope/AdditionalFields"),"discount_curve").text="Yield/EUR/EUR6M"
    if mutation=="swap-action":
        actions=ET.SubElement(ois,"TradeActions")
        ET.SubElement(ET.SubElement(actions,"TradeAction"),"Type").text="Break"
    case=_stage(original_sources,tmp_path/"ingot","fra",(fra,ois),
        analytics=("npv","cashflow","simulation","xva"),seed=271)
    if mutation in {"ibor","overnight"}:
        config=ET.parse(case/"Input/ore.xml").getroot()
        convention_file=case/"Input"/config.findtext("./Setup/Parameter[@name='conventionsFile']")
        tree=ET.parse(convention_file);root=tree.getroot()
        tag,name=("IborIndex","EUR-EURIBOR-6M") if mutation=="ibor" else ("OvernightIndex","USD-FedFunds")
        node=ET.SubElement(root,tag)
        for field,value in (("Id",name),("FixingCalendar","TARGET" if mutation=="ibor" else "US"),
                            ("DayCounter","A365F"),("SettlementDays","0"),
                            ("BusinessDayConvention","MF"),("EndOfMonth","true")):
            ET.SubElement(node,field).text=value
        tree.write(convention_file)
    run=_execute(case)
    assert run.returncode==255 and expected in run.stdout+run.stderr
    assert not (case/"Output/npv.csv").exists()
    receipt=json.loads((case/"Output/ingot_original_report_manifest.json").read_text())
    assert receipt["complete"] is False and not receipt["computed_report_files"]
