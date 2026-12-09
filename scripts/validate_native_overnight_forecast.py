#!/usr/bin/env python3
"""Fresh native ORE coupon oracle using the active Prime market strip.

The native XML portfolio is synthetic and limited to strictly future single
ON coupons. Unlike calibration helpers, native XML trade input does not
parse TelescopicValueDates; use the actual full fixing grid for trade reports.
"""
from __future__ import annotations

import argparse
import csv
from datetime import date
import json
from pathlib import Path
import subprocess

import QuantLib as ql

from ingot.adapters.market_inputs.ore_helper_curve import build_ore_helper_curve
from ingot.cashflows.native_overnight_forecast import (
    NativeOvernightForecastSpec, value_native_overnight_forecast,
)
from validate_average_ois_sources import prepare_prime, digest, indexed, numeric


def synthetic_trade(spec,identity):
    return f"""<Trade id="{identity}"><TradeType>Swap</TradeType><Envelope>
 <CounterParty>CPTY_A</CounterParty><NettingSetId>CPTY_A</NettingSetId><AdditionalFields/></Envelope>
 <SwapData><LegData><LegType>Floating</LegType><Payer>false</Payer><Currency>USD</Currency>
 <Notionals><Notional>{spec.notional}</Notional></Notionals><DayCounter>A360</DayCounter>
 <PaymentConvention>MF</PaymentConvention><PaymentCalendar>US</PaymentCalendar>
 <PaymentLag>{spec.payment_lag_business_days}</PaymentLag>
 <FloatingLegData><Index>{spec.index}</Index>
 <Spreads><Spread>{spec.spread}</Spread></Spreads><Gearings><Gearing>{spec.gearing}</Gearing></Gearings>
 <FixingDays>0</FixingDays><IsAveraged>{str(spec.method=="averaged").lower()}</IsAveraged>
 <Lookback>{spec.lookback_days}D</Lookback><RateCutoff>{spec.rate_cutoff_days}</RateCutoff>
 </FloatingLegData><ScheduleData><Rules>
 <StartDate>{spec.accrual_start:%Y%m%d}</StartDate><EndDate>{spec.accrual_end:%Y%m%d}</EndDate>
 <Tenor>1Y</Tenor><Calendar>US</Calendar><Convention>MF</Convention><TermConvention>MF</TermConvention>
 <Rule>Backward</Rule><EndOfMonth>false</EndOfMonth></Rules></ScheduleData>
 </LegData></SwapData></Trade>"""


def cases():
    # Presidents' Day, native strip knot, no-cutoff control, and long coupon.
    intervals=(
        (date(2016,2,16),date(2016,2,23),1,2,2),
        (date(2016,3,8),date(2016,3,17),1,2,2),
        (date(2016,3,8),date(2016,3,17),0,0,1),
        (date(2016,3,8),date(2016,6,8),2,2,3),
    )
    return {f"{method}-{i}":NativeOvernightForecastSpec(
        "USD-FedFunds",start,end,date(2016,2,5),1e6,method,back,cutoff,lag,1.4,.002)
        for method in ("averaged","compounded") for i,(start,end,back,cutoff,lag) in enumerate(intervals)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--ore",required=True,type=Path)
    parser.add_argument("--examples-root",required=True,type=Path)
    parser.add_argument("--workspace",required=True,type=Path)
    args=parser.parse_args()
    ore,examples,root=(path.resolve() for path in (args.ore,args.examples_root,args.workspace))
    root.mkdir(exist_ok=False,parents=True)
    case,ore_xml,output,source=prepare_prime(examples,root,None)
    portfolio=cases()
    (case/"Input"/"portfolio_prime.xml").write_text("<Portfolio>"+(
        "".join(synthetic_trade(spec,key) for key,spec in portfolio.items()))+"</Portfolio>")
    inputs={str(p.relative_to(root)):digest(p) for p in sorted(root.rglob("*")) if p.is_file()}
    process=subprocess.run([str(ore),str(ore_xml.relative_to(case))],cwd=case,capture_output=True,text=True)
    if process.returncode:
        raise RuntimeError(process.stdout[-2500:]+process.stderr[-2500:])
    curve=build_ore_helper_curve(curve_id="USD-FedFunds",**source).curve
    with (output/"flows.csv").open() as file:
        rows=indexed(csv.DictReader(file),lambda r:(r["#TradeId"],int(r["LegNo"]),int(r["CashflowNo"])))
    assert rows.keys()=={(key,0,1) for key in portfolio}
    results={}
    for key,spec in portfolio.items():
        value=value_native_overnight_forecast(spec,curve,payment_day_counter=ql.Actual360(),
            payment_calendar=ql.UnitedStates(ql.UnitedStates.Settlement),payment_convention=ql.ModifiedFollowing)
        row=rows[key,0,1]
        for actual,label in ((spec.accrual_start,"AccrualStartDate"),(spec.accrual_end,"AccrualEndDate"),
                (value.payment_date,"PayDate"),(value.observations.fixing_date,"fixingDate")):
            assert str(actual)==row[label],(key,label,actual,row[label])
        assert row["Currency"]=="USD" and row["FlowType"]=="InterestProjected"
        errors={"amount":abs(value.amount-numeric(row,"Amount")),
                "coupon":abs(value.rate-numeric(row,"Coupon")),
                "index_rate":abs(value.index_rate-numeric(row,"fixingValue")),
                "accrual":abs(value.accrual_fraction-numeric(row,"Accrual"))}
        assert errors["amount"]<=5.1e-5 and max(errors[x] for x in ("coupon","index_rate","accrual"))<=5.1e-11,errors
        # Native source XML has a full fixing grid; helper telescopic reporting
        # has a different date coordinate but the all-forward rate is unchanged.
        from dataclasses import replace
        telescopic=value_native_overnight_forecast(replace(spec,telescopic_value_dates=True),curve,
            payment_day_counter=ql.Actual360(),payment_calendar=ql.UnitedStates(ql.UnitedStates.Settlement),
            payment_convention=ql.ModifiedFollowing)
        assert abs(telescopic.amount-value.amount)<=1e-8
        results[key]={"errors":errors,"native_amount":numeric(row,"Amount"),"ingot_amount":value.amount,
                      "fixing_date":str(value.observations.fixing_date),
                      "observation_weights":value.observations.weights,
                      "observations":[str(d) for d in value.observations.value_dates]}
    receipt={"native_binary_sha256":digest(ore),"inputs":inputs,"trades":results}
    (root/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps({"trades":len(results),"max_errors":{field:max(v["errors"][field] for v in results.values())
                     for field in ("amount","coupon","index_rate","accrual")}},indent=2))


if __name__=="__main__":
    main()
