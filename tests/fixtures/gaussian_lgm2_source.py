"""Pinned ORE historical quotes/calibrated curves with explicit train and holdout.

Source market and conventions: ore_mpor_predecessor/Examples/Input.
Portfolio contract definitions: existing multi_swap raw fixture.
The fixed factor shape was selected on the initial exploratory basket;
3Y and 4Y holdout tenors were not used in that exploration or subsequent fit.
"""
from datetime import date
from hashlib import sha256
from pathlib import Path
from shutil import copytree, copyfile
from math import sqrt,pi
import xml.etree.ElementTree as ET

from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.adapters.ore_market_build import build_source_bound_market
from ingot import (Portfolio,MarketInputs,MarketConfiguration,NativeScenarioConfiguration,
                   NativeCreditConfiguration,NativeNettingCredit,ValuationSettings)
from ingot.market.native_inputs import DatedCurve
from ingot.native_gaussian_lgm2 import gaussian_curve_view,GaussianLgm2XvaRequest
from ingot.calibration import (SwaptionQuoteSpec,parse_ore_swaption_quotes,compile_instrument,
    SwaptionConvention,SwaptionModelProfile)
from ingot.calibration.gaussian_lgm2 import (calibrate_gaussian_lgm2,prepare_gaussian_swaption,
                                             price_gaussian_swaption)
from ingot.simulation.gaussian_lgm2 import GaussianLgm2Parameters, GaussianVolatility
from ingot.credit import HazardRateNodes

ROOT=Path(__file__).parent
MARKET=ROOT/"ore_mpor_predecessor/Examples/Input"


def source_case(directory):
    path=directory/"Input"
    copytree(ROOT/"multi_swap/Input",path)
    for name in ("conventions.xml","curveconfig.xml","todaysmarket.xml","pricingengine.xml","fixings_20160205.txt"):
        copyfile(MARKET/name,path/name)
    copyfile(MARKET/"market_20160205.txt",path/"market_20160205_flat.txt")
    # Source-specified indexed coupon policy must match both the native
    # path contract and independently executed ORE; legacy XML defaults
    # otherwise calibrate at-par while the path uses indexed coupons.
    tree=ET.parse(path/"ore.xml")
    setup=tree.getroot().find("Setup")
    for key in ("useAtParCouponsTrades","useAtParCouponsCurves"):
        field=setup.find(f"Parameter[@name='{key}']")
        if field is None: field=ET.SubElement(setup,"Parameter",name=key)
        field.text="false"
    tree.write(path/"ore.xml",encoding="utf-8",xml_declaration=True)
    raw=read_request(path/"ore.xml")
    snapshot=load_market_snapshot(raw)
    m=build_source_bound_market(raw,snapshot)
    asof=raw.context.asof;code=raw.context.base_currency
    receipt=sha256(repr(tuple(sorted(snapshot.source_sha256.items()))).encode()).hexdigest()
    def dated(curve,ref):
        return DatedCurve(ref,code,tuple((d.to_date(),float(df)) for d,df in curve.nodes()),
                          curve.dayCounter().name(),provenance=f"source-calibrated:{receipt}:{ref}")
    discount=dated(m.discount_curves[code],"discount")
    index=next(iter(m.forwarding_curves))
    projection=dated(m.forwarding_curves[index],"projection")
    cv=gaussian_curve_view(discount,asof,"ACT/365F")
    pv=gaussian_curve_view(projection,asof,"ACT/365F")
    conv=SwaptionConvention(profile=SwaptionModelProfile(code,"TARGET","EUR-CMS-30Y",index),
                            model_day_count="ACT/365F",smile_policy="flat_normal",
                            fixed_day_count="30/360 BOND BASIS")
    def basket(tenors):
        specs=tuple(SwaptionQuoteSpec(expiry,term) for expiry in ("1Y","3Y","5Y") for term in tenors)
        quotes=parse_ore_swaption_quotes(MARKET/"market_20160205.txt",asof,specs,cv,conv,projection_curve=pv)
        return tuple(compile_instrument(q,asof,cv,conv,projection_curve=pv) for q in quotes)
    train=basket(("2Y","5Y","10Y"))
    holdout=basket(("3Y","4Y"))
    knots=tuple(sorted({i.expiry_time for i in train}))[:-1]
    p=GaussianLgm2Parameters(asof,"ACT/365F",.01,.25,-.95,
        GaussianVolatility(knots,(.012,.012,.012)),GaussianVolatility(knots,(.018,.015,.012)))
    return raw,m,discount,projection,cv,pv,train,holdout,p,index


def source_calibrated_requests(directory,*,paths=2048,seed=42):
    raw,m,d,p,cv,pv,train,holdout,shape,index=source_case(directory)
    fits=tuple(calibrate_gaussian_lgm2(train,cv,shape,projection_curve=pv,one_factor=single)
               for single in (True,False))
    asof=raw.context.asof;code=raw.context.base_currency
    own=HazardRateNodes("BANK",asof,"ACT/365F",(asof,date(2031,1,1)),(.012,.012),"error","illustrative")
    cp=HazardRateNodes("CPTY_A",asof,"ACT/365F",(asof,date(2031,1,1)),(.02,.02),"error","illustrative")
    credit=NativeCreditConfiguration((NativeNettingCredit("CPTY_A","CPTY_A",cp,own,.4,.4),))
    # Monthly observations plus exact contractual fixing/payment dates.
    from ingot.conventions.calendars import resolve_calendar
    import QuantLib as ql
    calendar=resolve_calendar("TARGET")
    start=ql.Date.from_date(asof)
    observations=tuple(sorted({asof,*(calendar.advance(start,i,ql.Months).to_date()
                     for i in range(1,62))}))
    requests=tuple(GaussianLgm2XvaRequest(raw.context,Portfolio(raw.portfolio),
            MarketInputs(asof,(d,p),m.fixings,"pinned historical calibrated source"),
            MarketConfiguration("gaussian-lgm-source",{code:"discount"},{index:"projection"}),
            f,NativeScenarioConfiguration(observations,paths,seed,.99),credit,ValuationSettings())
            for f in fits)
    holdout_errors=[]
    for f in fits:
        errors=[]
        for i in holdout:
            plan=prepare_gaussian_swaption(i,cv,f.parameters,projection_curve=pv)
            price=price_gaussian_swaption(plan,f.parameters,order=64)
            errors.append((price-i.target_price)/(i.annuity*sqrt(i.quote_expiry_time/(2*pi)))*1e4)
        holdout_errors.append(tuple(errors))
    return requests,fits,tuple(holdout_errors),holdout
