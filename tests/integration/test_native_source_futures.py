"""Fresh native ORE proof of overnight and term futures curve helpers."""
import csv
import os
from pathlib import Path
from shutil import copytree
import subprocess
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import QuantLib as ql

from ingot.adapters.market_inputs.ore_helper_curve import build_ore_helper_curve
from ingot.adapters.market_inputs.exposure_ccs_yield_recipes import build_ccs_source_yield_curve
from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.market.build import build_market_from_snapshot
from tests.fixtures.test_source_roots import ORE_GIT_ROOT

pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                               reason="independent native ORE executable is opt-in")
ROOT = Path(__file__).resolve().parents[1]
ORACLE = Path(os.environ.get("INGOT_ORE_EXECUTABLE",
    ORE_GIT_ROOT / "build/apple-make-relwithdebinfo-arm64/App/ORE"))


def _stage(case, *, method, rule, mixed=False):
    dst = case / "Input"
    copytree(ROOT / "fixtures/eur_ois_bootstrap/Input", dst)
    cfg = ET.parse(dst / "curveconfig.xml")
    config = cfg.getroot()
    overnight = method is not None
    curve_id = "EUR1D" if overnight else "EUR6M"
    curve = config.find(f"./YieldCurves/YieldCurve[CurveId='{curve_id}']")
    segments = curve.find("Segments")
    kept_ois = None
    for segment in tuple(segments):
        if mixed and segment.findtext("Type") == "OIS":
            kept_ois = segment
            for q in tuple(segment.find("Quotes")):
                if q.text.rsplit("/",1)[-1] not in {"2Y","5Y","10Y"}:
                    segment.find("Quotes").remove(q)
        segments.remove(segment)
    future = ET.SubElement(segments,"Simple")
    ET.SubElement(future,"Type").text = "Future"
    ET.SubElement(future,"Conventions").text = "NEW-FUTURE"
    ET.SubElement(future,"PillarChoice").text = "LastRelevantPillarDate" if overnight else "MaturityDate"
    ET.SubElement(future,"ProjectionCurve").text = curve_id
    quotes = ET.SubElement(future,"Quotes")
    if kept_ois is not None:
        segments.append(kept_ois)
    if overnight and rule == "FirstDayOfMonth":
        keys = {f"OI_FUTURE/PRICE/EUR/2016-{month:02d}/TEST:EONIA/1M": value
                for month,value in ((1,99.1),(2,99.4),(3,100.15),(4,100.25))}
    elif overnight:
        keys = {f"OI_FUTURE/PRICE/EUR/2016-{month:02d}/TEST:EONIA/3M": value
                for month,value in ((6,100.15),(9,100.25),(12,99.7))}
    else:
        keys = {f"MM_FUTURE/PRICE/EUR/2016-{month:02d}/TEST:IBOR/6M":value
                for month,value in ((1,99.1),(3,100.15),(9,100.25))}
    for key in keys:
        ET.SubElement(quotes,"Quote").text = key
    cfg.write(dst/"curveconfig.xml")
    conv = ET.parse(dst/"conventions.xml")
    node = ET.SubElement(conv.getroot(),"Future")
    ET.SubElement(node,"Id").text = "NEW-FUTURE"
    ET.SubElement(node,"Index").text = "EUR-EONIA" if overnight else "EUR-EURIBOR-6M"
    ET.SubElement(node,"DateGenerationRule").text=rule
    if overnight:
        ET.SubElement(node,"OvernightIndexFutureNettingType").text=method
        # Deliberately different reference calendar for monthly contracts.
        if rule == "FirstDayOfMonth":
            ET.SubElement(node,"Calendar").text="UK"
            (dst/"fixings_20160205.txt").write_text("\n".join(
                f"201602{day:02d} EUR-EONIA 0.01{day}" for day in range(1,5))+"\n20160205 EUR-EONIA 0.5\n")
    conv.write(dst/"conventions.xml")
    market = dst/"market_20160205_flat.txt"
    market.write_text(market.read_text()+"\n"+"\n".join(
        f"20160205 {key} {value}" for key,value in keys.items())+"\n")
    ore=ET.parse(dst/"ore.xml")
    analytic=ore.getroot().find("./Analytics/Analytic[@type='curves']")
    analytic.find("Parameter[@name='active']").text="Y"
    ET.SubElement(analytic,"Parameter",name="outputTodaysMarketCalibration").text="Y"
    ore.write(dst/"ore.xml")
    return dst,curve_id


@pytest.mark.parametrize("method,rule,mixed",[
    ("Averaging","FirstDayOfMonth",False),("Compounding","FirstDayOfMonth",True),
    ("Compounding","IMM",False),(None,"SecondThursday",False),
])
def test_native_source_future_helpers(tmp_path,method,rule,mixed):
    if not ORACLE.is_file():
        pytest.skip("native executable unavailable")
    raw,curve_id=_stage(tmp_path/"ingot",method=method,rule=rule,mixed=mixed)
    native,_=_stage(tmp_path/"native",method=method,rule=rule,mixed=mixed)
    assert {p.name:p.read_bytes() for p in raw.iterdir()}=={p.name:p.read_bytes() for p in native.iterdir()}
    proc=subprocess.run([str(ORACLE.resolve()),"Input/ore.xml"],cwd=native.parent,
                        capture_output=True,text=True,timeout=120)
    assert proc.returncode==0,proc.stdout+proc.stderr
    request=read_request(raw/"ore.xml",analytic_scope=frozenset({"npv","cashflow"}))
    market=build_market_from_snapshot(request,load_market_snapshot(request))
    source=dict(asof=request.context.asof,curve_config_file=raw/"curveconfig.xml",
                conventions_file=raw/"conventions.xml",market_file=raw/"market_20160205_flat.txt",
                fixings_file=raw/"fixings_20160205.txt",capture_cashflows=True)
    typed=build_ore_helper_curve(curve_id=curve_id,**source)
    raw_closure=build_ccs_source_yield_curve(reference=f"Yield/EUR/{curve_id}",available_curves={},**source)
    report=native.parent/"Output"
    with (report/"todaysmarketcalibration.csv").open() as f:
        native_nodes={row["ResultKey1"]:float(row["ResultValue"]) for row in csv.DictReader(f)
                      if row["MarketObjectId"]==curve_id and row["ResultId"]=="discountFactor"}
    with (report/"todaysmarketcalibration_cashflows.csv").open() as f:
        native_flows={(row["MdLabel"],int(row["LegNo"]),int(row["CashflowNo"])):row
                      for row in csv.DictReader(f) if row["MarketObjectId"]==curve_id}
    assert len(native_nodes)==(6 if mixed else 3 if method else 2)
    observed=(market.discount_curves["EUR"] if method else market.forwarding_curves["EUR-EURIBOR-6M"])
    for closure in (typed,raw_closure):
        points={str(p.maturity):closure.curve.discount(ql.Date.from_date(p.maturity)) for p in closure.pillars}
        assert points.keys()==native_nodes.keys()
        np.testing.assert_allclose(list(points.values()),[native_nodes[k] for k in points],rtol=0.,atol=5.1e-9)
        np.testing.assert_allclose(list(points.values()),[observed.discount(ql.Date.from_date(p.maturity))
                                                       for p in closure.pillars],rtol=0.,atol=1e-12)
        flows={(group.quote_key,row.leg_no,row.cashflow_no):row
               for group in closure.cashflows for row in group.cashflows}
        assert flows.keys()==native_flows.keys()
        for key,row in flows.items():
            expected=native_flows[key]
            assert str(row.pay_date)==expected["PayDate"]
            assert ("#N/A" if row.accrual_start_date is None else str(row.accrual_start_date))==expected["AccrualStartDate"]
            assert ("#N/A" if row.accrual_end_date is None else str(row.accrual_end_date))==expected["AccrualEndDate"]
            assert row.flow_type==expected["FlowType"]
            assert abs(row.amount-float(expected["Amount"]))<1.1e-4
            assert abs(row.discount_factor-float(expected["DiscountFactor"]))<5.1e-11
            if row.accrued_amount is not None:
                assert abs(row.accrued_amount-float(expected["AccruedAmount"]))<1.1e-4
