"""Native exercise source fixing cutoff on an independently staged live swap."""
from __future__ import annotations

import csv
import json
import os
import shutil
from xml.etree import ElementTree as ET

import pytest

from .cases import original_sources, _stage, _swap, _execute, _raw_hashes

pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
    reason="fresh native source-fixing comparison is opt-in")


def _rows(case, filename, keys):
    with (case/"Output"/filename).open() as stream:
        rows=list(csv.DictReader(stream))
    result={tuple(row[key] for key in keys): row for row in rows}
    assert len(result)==len(rows)
    return result


def test_exercise_raw_today_and_future_fixing_cutoffs(original_sources,tmp_path):
    portfolio=ET.parse(original_sources/"Exposure/Input/portfolio_swaption.xml").getroot()
    swap=_swap(portfolio.find("Trade[@id='ForwardSwap']"),"TodayFixingLiveSwap",
               "CPTY_A","EUR",8_000_000,.015,"2016-02-09","2020-02-10",pay_fixed=True)
    option=portfolio.find("Trade[@id='EuropeanSwaptionPhysical']")
    case=_stage(original_sources,tmp_path/"ingot","swaption",(swap,option),
        analytics=("npv","cashflow","simulation","xva"),seed=271)
    sim=case/"Input/simulation.xml"
    tree=ET.parse(sim);tree.find("./Parameters/Samples").text="8";tree.write(sim)
    ore=case/"Input/ore.xml"
    tree=ET.parse(ore);setup=tree.find("Setup")
    setup.find("Parameter[@name='implyTodaysFixings']").text="Y"
    tree.find("./Analytics/Analytic[@type='npv']/Parameter[@name='additionalResults']").text="N"
    tree.write(ore)
    fixings=(ore.parent/setup.findtext("Parameter[@name='fixingDataFile']")).resolve()
    with fixings.open("a") as stream:
        # This trade really fixes on t0. A raw future observation is not
        # historical either: neither may substitute for modeled index rates.
        stream.write("\n20160205 EUR-EURIBOR-3M 0.081\n20160505 EUR-EURIBOR-3M 0.093\n")
    shutil.copytree(tmp_path/"ingot",tmp_path/"native")
    shutil.copytree(tmp_path/"ingot",tmp_path/"loaded")
    b=tmp_path/"native/Examples/Case"
    n=tmp_path/"loaded/Examples/Case"
    n_ore=n/"Input/ore.xml"
    tree=ET.parse(n_ore);tree.find("./Setup/Parameter[@name='implyTodaysFixings']").text="N";tree.write(n_ore)

    hashes=_raw_hashes(case)
    assert hashes==_raw_hashes(b)
    ingot,native=_execute(case),_execute(b,native=True)
    assert ingot.returncode==native.returncode==0,ingot.stdout+ingot.stderr+native.stdout+native.stderr
    assert hashes==_raw_hashes(case)==_raw_hashes(b)
    raw=_rows(case,"npv.csv",("#TradeId",))
    want=_rows(b,"npv.csv",("#TradeId",))
    assert raw.keys()==want.keys()=={("TodayFixingLiveSwap",),("EuropeanSwaptionPhysical",)}
    assert raw==want
    flows=_rows(case,"flows.csv",("#TradeId","LegNo","CashflowNo"))
    oracle=_rows(b,"flows.csv",("#TradeId","LegNo","CashflowNo"))
    assert flows.keys()==oracle.keys()
    for key,row in flows.items():
        for field,val in row.items():
            if field in {"PresentValue","PresentValue(Base)"}:
                assert float(val)==pytest.approx(float(oracle[key][field]),abs=1e-7,rel=0)
            else:
                assert val==oracle[key][field]
    chosen=[row for row in flows.values()
            if row["#TradeId"]=="TodayFixingLiveSwap" and row["fixingDate"]=="2016-02-05"]
    assert len(chosen)==1 and abs(float(chosen[0]["fixingValue"]) - .081)>.05
    future=[row for row in flows.values()
            if row["#TradeId"]=="TodayFixingLiveSwap" and row["fixingDate"]=="2016-05-05"]
    assert len(future)==1 and abs(float(future[0]["fixingValue"]) - .093)>.05
    marks=_rows(case,"rawcube.csv",("#Id","DateIndex","Sample"))
    native_marks=_rows(b,"rawcube.csv",("#Id","DateIndex","Sample"))
    assert marks.keys()==native_marks.keys()
    for key,row in marks.items():
        if key[0]=="TodayFixingLiveSwap":
            assert float(row["Value"])==pytest.approx(float(native_marks[key]["Value"]),rel=1e-7,abs=.000101)
    result=_execute(n)
    assert result.returncode==255 and "fixing-aware calibration" in result.stdout+result.stderr
    receipt=json.loads((n/"Output/ingot_original_report_manifest.json").read_text())
    assert not receipt["complete"] and not receipt["computed_report_files"]
    assert not (n/"Output/npv.csv").exists() and not (n/"Output/rawcube.csv").exists()
    # Direct ordinary report entry cannot bypass the same cutoff guard.
    from ingot.adapters.ore_exposure_market import assemble_exposure_market
    from ingot.adapters.report_inputs.exposure_exercise_ordinary import build_pricing_market_exercise_reports
    assembly=assemble_exposure_market(n_ore,include_simulation_index_curves=True)
    with pytest.raises(ValueError,match="fixing-aware calibration"):
        build_pricing_market_exercise_reports(assembly)
