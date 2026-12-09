#!/usr/bin/env python3
"""Independent native ORE composite curve and quote-response audit.

Stage only source inputs; no native outputs are consumed by the INGOT builder.
Each run creates a fresh directory and records exact input and binary identities.
"""
from __future__ import annotations

import argparse
import csv
from datetime import date
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from shutil import copy2, copytree
import subprocess
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.ore_helper_curve import build_ore_helper_curve

RATE_KEY = "IR_SWAP/RATE/USD/2D/3M/7Y"
SPREAD_KEY = "BASIS_SWAP/BASIS_SPREAD/3M/1D/USD/LIBOR_PRIME/7Y"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def indexed(rows,key):
    result={}
    for row in rows:
        identity=key(row)
        if identity in result:
            raise AssertionError(f"duplicate native key {identity}")
        result[identity]=row
    return result


def numeric(row, column):
    result=float(row[column])
    if not isfinite(result):
        raise AssertionError(f"nonfinite native {column}")
    return result


def compare_curve(curve_id,result,rows,flows):
    selected=[r for r in rows if r["MarketObjectId"]==curve_id]
    native=indexed((r for r in selected if r["ResultId"]=="discountFactor"),
                   lambda r:(r["ResultKey2"],r["ResultKey1"]))
    quotes=indexed((r for r in selected if r["ResultId"]=="mdQuote"),
                   lambda r:(r["ResultKey2"],r["ResultKey1"]))
    ours={(p.quote_key,str(p.maturity)):result.curve.discount(ql.Date.from_date(p.maturity))
          for p in result.pillars}
    assert native.keys()==ours.keys()==quotes.keys()
    df_error=max(abs(numeric(native[k],"ResultValue")-ours[k]) for k in ours)
    assert df_error<=5.1e-9,df_error
    for p in result.pillars:
        assert abs(numeric(quotes[(p.quote_key,str(p.maturity))],"ResultValue")-p.quote)<=5.1e-9
        if p.source_quote_components:
            assert dict(p.source_quote_components)=={p.quote_key:p.quote,p.target_quote_id:p.target_quote}
            assert abs(p.target_quote-p.target_implied_quote)<=1e-9
    native_cf=indexed((r for r in flows if r["MarketObjectId"]==curve_id
                       and r["RateHelperType"]=="Average OIS"),
                      lambda r:(r["MdLabel"],int(r["LegNo"]),int(r["CashflowNo"])))
    ours_cf={(g.quote_key,r.leg_no,r.cashflow_no):r for g in result.cashflows
             if g.helper_type=="Average OIS" for r in g.cashflows}
    assert native_cf and native_cf.keys()==ours_cf.keys()
    errors={x:0. for x in ("amount","discount_factor","coupon","accrual","fixing_value","pv")}
    for key,row in ours_cf.items():
        ref=native_cf[key]
        for attr,col in (("pay_date","PayDate"),("accrual_start_date","AccrualStartDate"),
                         ("accrual_end_date","AccrualEndDate"),("fixing_date","fixingDate"),
                         ("currency","Currency"),("flow_type","FlowType")):
            value=getattr(row,attr)
            assert (str(value) if value is not None else "#N/A")==ref[col],(key,attr)
        for attr,col in (("amount","Amount"),("discount_factor","DiscountFactor"),
                         ("coupon","Coupon"),("accrual","Accrual"),("fixing_value","fixingValue")):
            value=getattr(row,attr)
            if value is None:
                assert ref[col]=="#N/A"
            else:
                errors[attr]=max(errors[attr],abs(value-numeric(ref,col)))
        errors["pv"]=max(errors["pv"],abs(row.amount*row.discount_factor-numeric(ref,"PresentValue")))
    assert errors["amount"]<=1e-5 and errors["pv"]<=1e-5,errors
    assert all(errors[x]<=5.1e-11 for x in ("coupon","discount_factor","accrual","fixing_value")),errors
    return {"pillars":len(ours),"flow_rows":len(ours_cf),"df_error":df_error,"flow_errors":errors,
            "nodes":{"/".join(k):v for k,v in ours.items()}}


def prepare_prime(examples,root,bump_key):
    case=root/"Examples"/"CurveBuilding"
    source=case/"Input";source.mkdir(parents=True)
    for name in ("ore_prime.xml","curveconfig_prime.xml","conventions_prime.xml",
                 "todaysmarket_prime.xml","portfolio_prime.xml","market_20160205.txt","fixings_20160205.txt"):
        copy2(examples/"CurveBuilding"/"Input"/name,source/name)
    shared=root/"Examples"/"Input";shared.mkdir()
    copy2(examples/"Input"/"pricingengine.xml",shared/"pricingengine.xml")
    ore=ET.parse(source/"ore_prime.xml")
    analytic=ore.getroot().find("./Analytics/Analytic[@type='curves']")
    ET.SubElement(analytic,"Parameter",name="outputTodaysMarketCalibration").text="Y"
    ore.write(source/"ore_prime.xml")
    market=source/"market_20160205.txt"
    if bump_key:
        count=0
        lines=[]
        for line in market.read_text().splitlines():
            tokens=line.split()
            if len(tokens)==3 and tokens[1]==bump_key:
                tokens[2]=format(float(tokens[2])+.0001,".12g")
                line=" ".join(tokens);count+=1
            lines.append(line)
        assert count==1,(bump_key,count)
        market.write_text("\n".join(lines)+"\n")
    return (case,source/"ore_prime.xml",case/"Output"/"prime",
            dict(asof=date(2016,2,5),curve_config_file=source/"curveconfig_prime.xml",
                 conventions_file=source/"conventions_prime.xml",market_file=market,
                 capture_cashflows=True))


def prepare_academy(examples,root):
    source=root/"Input"
    copytree(examples/"Academy"/"FC003_Reporting_Currency"/"Input",source)
    ore=ET.parse(source/"ore.xml")
    analytic=ET.SubElement(ore.getroot().find("Analytics"),"Analytic",type="curves")
    for key,value in (("active","Y"),("configuration","default"),("grid","240,1M"),
                      ("outputFileName","curves.csv"),("outputTodaysMarketCalibration","Y")):
        ET.SubElement(analytic,"Parameter",name=key).text=value
    ore.write(source/"ore.xml")
    return (root,source/"ore.xml",root/"Output",
            dict(asof=date(2021,6,24),curve_config_file=source/"curveconfig.xml",
                 conventions_file=source/"conventions.xml",market_file=source/"marketdata.txt",
                 capture_cashflows=True))


def run(ore,examples,root,*,academy=False,bump_key=None):
    case,ore_xml,output,args=(prepare_academy(examples,root) if academy else
                             prepare_prime(examples,root,bump_key))
    receipt={str(p.relative_to(root)):digest(p) for p in sorted(root.rglob("*")) if p.is_file()}
    process=subprocess.run([str(ore),str(ore_xml.relative_to(case))],cwd=case,capture_output=True,text=True)
    if process.returncode:
        raise RuntimeError(process.stdout[-2500:]+process.stderr[-2500:])
    with (output/"todaysmarketcalibration.csv").open() as file:
        rows=list(csv.DictReader(file))
    with (output/"todaysmarketcalibration_cashflows.csv").open() as file:
        flows=list(csv.DictReader(file))
    fed=build_ore_helper_curve(curve_id="USD-FedFunds",**args)
    results={"USD-FedFunds":compare_curve("USD-FedFunds",fed,rows,flows)}
    if not academy:
        prime=build_ore_helper_curve(curve_id="USD-Prime",dependency_curves={"USD-FedFunds":fed.curve},**args)
        results["USD-Prime"]=compare_curve("USD-Prime",prime,rows,flows)
    return {"inputs":receipt,"curves":results,"bump_key":bump_key}


def largest_change(base,bumped,curve):
    a,b=(result["curves"][curve]["nodes"] for result in (base,bumped))
    assert a.keys()==b.keys()
    return max(abs(a[k]-b[k]) for k in a)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--ore",required=True,type=Path)
    parser.add_argument("--examples-root",required=True,type=Path)
    parser.add_argument("--workspace",required=True,type=Path)
    args=parser.parse_args()
    ore,examples,root=(path.resolve() for path in (args.ore,args.examples_root,args.workspace))
    root.mkdir(exist_ok=False,parents=True)
    results={name:run(ore,examples,root/name,bump_key=key)
             for name,key in (("base",None),("rate_bump",RATE_KEY),("spread_bump",SPREAD_KEY))}
    results["academy"]=run(ore,examples,root/"academy",academy=True)
    changes={name:{curve:largest_change(results["base"],results[name],curve)
                   for curve in ("USD-FedFunds","USD-Prime")}
             for name in ("rate_bump","spread_bump")}
    assert changes["rate_bump"]["USD-FedFunds"]>1e-5
    assert changes["rate_bump"]["USD-Prime"]>1e-5
    assert changes["spread_bump"]["USD-FedFunds"]==0.
    assert changes["spread_bump"]["USD-Prime"]>1e-5
    receipt={"native_binary_sha256":digest(ore),"quote_response":changes,"runs":results}
    (root/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps({"quote_response":changes,
         "runs":{name:{curve:{k:v for k,v in values.items() if k!="nodes"}
                       for curve,values in result["curves"].items()} for name,result in results.items()}},indent=2))


if __name__=="__main__":
    main()
