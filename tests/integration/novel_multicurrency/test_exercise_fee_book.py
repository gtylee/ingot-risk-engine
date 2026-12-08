"""Independent raw-native physical broken-coupon and callable penalty exercise."""
from __future__ import annotations

from copy import deepcopy
import csv
import json
import os
import shutil
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from .cases import original_sources,_stage,_execute,_raw_hashes

pytestmark=pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE")!="1",
    reason="selective fresh native exercise comparison is opt-in")


def _option(portfolio,kind,identifier):
    trade=deepcopy(portfolio.find("./Trade[@id='BermudanSwaptionPhysical']"))
    trade.set("id",identifier);trade.find("TradeType").text=kind
    data=trade.find("SwaptionData");data.tag=kind+"Data"
    option=data.find("OptionData");option.find("LongShort").text="Long"
    for child in option.find("ExerciseDates"):
        child.text=child.text[:4]+"-04-15"
    for field,value in (("MidCouponExercise","true"),("NoticePeriod","2D"),
            ("NoticeCalendar","TARGET"),("NoticeConvention","MF"),
            ("ExerciseFeeSettlementPeriod","3D"),("ExerciseFeeSettlementCalendar","TARGET"),
            ("ExerciseFeeSettlementConvention","MF")):
        ET.SubElement(option,field).text=value
    fees=ET.SubElement(option,"ExerciseFees")
    if kind=="Swaption":
        ET.SubElement(fees,"ExerciseFee",type="Absolute").text="50000"
    else:
        ET.SubElement(fees,"ExerciseFee",type="Percentage").text="0.002"
        ET.SubElement(fees,"ExerciseFee",type="Percentage",startDate="2028-01-01").text="0.001"
    return trade


def _rows(path,keys):
    with path.open() as stream:
        rows=list(csv.DictReader(stream))
    result={tuple(row[k] for k in keys):row for row in rows}
    assert len(rows)==len(result)
    return result


def test_native_physical_midcoupon_fee_and_callable_percentage_penalty(original_sources,tmp_path):
    portfolio=ET.parse(original_sources/"Exposure/Input/portfolio_swaption.xml").getroot()
    ids={"MidCouponWithFee","CallablePercentagePenalty"}
    trades=(_option(portfolio,"Swaption","MidCouponWithFee"),
            _option(portfolio,"CallableSwap","CallablePercentagePenalty"))
    case=_stage(original_sources,tmp_path/"ingot","swaption",trades,
        analytics=("npv","cashflow","simulation","xva"),seed=271)
    simulation=case/"Input/simulation.xml";tree=ET.parse(simulation)
    tree.find("./Parameters/Samples").text="8";tree.write(simulation)
    config=case/"Input/ore.xml";tree=ET.parse(config)
    tree.find("./Analytics/Analytic[@type='npv']/Parameter[@name='additionalResults']").text="N"
    tree.write(config)
    shutil.copytree(tmp_path/"ingot",tmp_path/"native")
    native=tmp_path/"native/Examples/Case"
    raw=_raw_hashes(case)
    assert raw==_raw_hashes(native)
    a,b=_execute(case),_execute(native,native=True)
    assert a.returncode==0,a.stdout+a.stderr
    assert b.returncode==0,b.stdout+b.stderr
    assert raw==_raw_hashes(case)==_raw_hashes(native)
    actual,expected=case/"Output",native/"Output"
    assert (actual/"npv.csv").read_bytes()==(expected/"npv.csv").read_bytes()
    observed=_rows(actual/"flows.csv",("#TradeId","LegNo","CashflowNo"))
    oracle=_rows(expected/"flows.csv",("#TradeId","LegNo","CashflowNo"))
    assert observed.keys()==oracle.keys() and len(observed)==98
    for key,row in observed.items():
        for field,value in row.items():
            if field in {"PresentValue","PresentValue(Base)"}:
                assert float(value)==pytest.approx(float(oracle[key][field]),abs=1e-7,rel=0)
            else:
                assert value==oracle[key][field]
    marks=_rows(actual/"rawcube.csv",("#Id","DateIndex","Sample"))
    reference=_rows(expected/"rawcube.csv",("#Id","DateIndex","Sample"))
    assert marks.keys()==reference.keys() and len(marks)==2*(81*8+1)
    for tid in ids:
        keys=[key for key in marks if key[0]==tid]
        assert all(marks[key]["Date"]==reference[key]["Date"] for key in keys)
        aa=np.array([float(marks[key]["Value"]) for key in keys])
        bb=np.array([float(reference[key]["Value"]) for key in keys])
        assert aa[0]==bb[0]  # independently sampled t0 float32
        assert np.sqrt(np.mean((aa-bb)**2)/np.mean(bb**2))<2e-4
    xva=_rows(actual/"xva.csv",("#TradeId","NettingSetId"))
    ref_xva=_rows(expected/"xva.csv",("#TradeId","NettingSetId"))
    assert xva.keys()==ref_xva.keys()
    for key,row in xva.items():
        assert float(row["CVA"])==pytest.approx(float(ref_xva[key]["CVA"]),rel=5e-4,abs=.01)
        assert row["DVA"]==ref_xva[key]["DVA"]=="0.00"
    scope=json.loads((actual/"observation_exercise_coverage.json").read_text())
    assert set(scope["included_trades"])==set(scope["native_wrapper_noncontractual_trades"])==ids
    assert not scope["excluded_trades"] and scope["complete_portfolio"]
    assert "not the distinct contractual-date economic ledger" in scope["native_wrapper_delivery_note"]
    for counts in scope["native_wrapper_exercise_counts"].values():
        assert sum(counts["by_notice"].values())+counts["not_exercised"]==8
    assert json.loads((actual/"ingot_original_report_manifest.json").read_text())["complete"]
