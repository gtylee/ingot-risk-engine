"""Ten actual named local term/ON conventions and CCS shared-event proof."""
from dataclasses import replace
from datetime import date
from math import exp
from hashlib import sha256

import numpy as np
import pytest
import QuantLib as ql

from ingot import (DatedCurve, MarketInputs, MarketConfiguration, ModelConfiguration,
                   Portfolio, Swap, SwapLeg, FXForward, NativeScenarioConfiguration, NativeNettingCredit,
                   NativeCreditConfiguration, ValuationContext, IndexConventionRegistry,
                   IndexOverrideSpec)
from ingot.credit import HazardRateNodes
from ingot.market.fx_spot import FxSpotQuote
from ingot.native_cross_currency import CrossCurrencyLgmRequest, run_cross_currency_lgm
from ingot.native_ccs_scenarios import NativeCcsComposition, resolve_native_ccs_composition, run_native_ccs_composition
from ingot.products.ccs import CCSContract, CCSContractBook, CCSCoupon, CCSPrincipalEvent, ResetNotional
from ingot.simulation.lgm import LGMParams
from ingot.simulation.cross_asset_lgm import FxLgmFactor
from ingot.market_builders.helper_ql_state import source_curve_ql_state

ASOF=date(2024,2,29)
START=date(2024,6,3)
END=date(2024,8,20)
HORIZON=date(2025,6,3)
CODES=("CAD","USD","EUR","GBP","CHF","JPY","AUD","NZD","SGD","HKD")
SPOTS=dict(zip(CODES,(1.,1.35,1.48,1.75,1.55,.009,.90,.82,1.,.17),strict=True))
TERM=dict(zip(CODES,("CAD-CDOR-3M","USD-LIBOR-3M","EUR-EURIBOR-3M",
                     "GBP-LIBOR-3M","CHF-LIBOR-3M","JPY-LIBOR-3M","AUD-BBSW-3M",
                     "NZD-BKBM-3M","SGD-SIBOR-3M","HKD-HIBOR-3M"),strict=True))
ON=dict(zip(CODES,("CAD-CORRA","USD-SOFR","EUR-ESTER","GBP-SONIA","CHF-SARON",
                   "JPY-TONAR","AUD-AONIA","NZD-OCR","SGD-SORA","HKD-HONIA"),strict=True))
# Actual ORE source declarations (QuantExt sgdsibor.hpp/hkdhonia.hpp, QuantLib
# nzocr.hpp), represented as caller configuration rather than core defaults.
DECLARATIONS=IndexConventionRegistry({
    "SGD-SIBOR-3M":IndexOverrideSpec("SGD-SIBOR-3M","SGD","A365F",2,"MF",False),
    "NZD-OCR":IndexOverrideSpec("NZD-OCR","NZD","A365F",0,overnight=True),
    "HKD-HONIA":IndexOverrideSpec("HKD-HONIA","HKD","A365F",0,overnight=True),
})


def _index(code,overnight,handle):
    """Independent explicit constructors; no INGOT registry in oracle."""
    if not overnight:
        direct={"CAD":ql.Cdor,"USD":ql.USDLibor,"EUR":ql.Euribor,"GBP":ql.GBPLibor,
                "CHF":ql.CHFLibor,"JPY":ql.JPYLibor,"AUD":ql.Bbsw}
        if code in direct:
            return direct[code](ql.Period("3M"),handle)
        ccy,cal,dc,lag={
            "NZD":(ql.NZDCurrency(),ql.NewZealand(),ql.ActualActual(ql.ActualActual.ISDA),2),
            "SGD":(ql.SGDCurrency(),ql.Singapore(),ql.Actual365Fixed(),2),
            "HKD":(ql.HKDCurrency(),ql.HongKong(),ql.Actual365Fixed(),0),
        }[code]
        return ql.IborIndex("independent-"+code,ql.Period("3M"),lag,ccy,cal,
                           ql.ModifiedFollowing,False,dc,handle)
    direct={"USD":ql.Sofr,"EUR":ql.Estr,"GBP":ql.Sonia,"JPY":ql.Tonar,"AUD":ql.Aonia}
    if code in direct:
        return direct[code](handle)
    ccy,cal,dc={
        "CAD":(ql.CADCurrency(),ql.Canada(),ql.Actual365Fixed()),
        "CHF":(ql.CHFCurrency(),ql.Switzerland(),ql.Actual360()),
        "NZD":(ql.NZDCurrency(),ql.NewZealand(),ql.Actual365Fixed()),
        "SGD":(ql.SGDCurrency(),ql.Singapore(),ql.Actual365Fixed()),
        "HKD":(ql.HKDCurrency(),ql.HongKong(),ql.Actual365Fixed()),
    }[code]
    return ql.OvernightIndex("independent-"+code,0,ccy,cal,dc,handle)


def request(paths=4,zero=False,overnight=True,forwards=False):
    curves=[]; trades=[]; projections={}; discounts={}
    for i,code in enumerate(CODES):
        discounts[code]=f"disc-{code}"
        for name,rate in [(discounts[code],.02+i*.002),
                          (f"proj-{TERM[code]}",.024+i*.002),
                          (f"proj-{ON[code]}",.023+i*.002)]:
            curves.append(DatedCurve(name,code,((ASOF,1.),(HORIZON,exp(-rate*(HORIZON-ASOF).days/365))),"A365F"))
        for name,tenor in [(TERM[code],"3M"),(ON[code],"1M")][:2 if overnight else 1]:
            projections[name]=f"proj-{name}"
            idx=_index(code,name==ON[code],ql.YieldTermStructureHandle())
            # Calendar is explicitly selected to match overnight observation endpoints.
            cal=code if name==TERM[code] else {"USD":"US-SOFR","EUR":"TARGET"}.get(code,code)
            if name==ON[code] and code=="GBP": cal="UK"
            common=dict(currency=code,notional=1e6/SPOTS[code],start=START,end=END,tenor=tenor,
                        calendar=cal,convention="MF",term_convention="MF",day_count=idx.dayCounter().name())
            legs=(SwapLeg(payer=True,leg_type="fixed",fixed_rate=.028,**common),
                  SwapLeg(payer=False,leg_type="float",index=name,spread=.001,
                          fixing_days_explicit=False,**common))
            trades.append(Swap(name,"cp","net",legs))
    if forwards:
        trades.extend((
            FXForward("cad-fx","cp","net",END,"USD",800000.,"CAD",1081000.),
            FXForward("cross-fx","cp","net",END,"SGD",500000.,"HKD",2900000.),
        ))
    rate_params={c:LGMParams.constant(0. if zero else .01,.03,model_reference_date=ASOF,
                                    model_day_counter="ACT/365F",provenance="manual-test") for c in CODES}
    factors=tuple(FxLgmFactor(c,"CAD",(),(0. if zero else .1,)) for c in CODES[1:])
    load=np.linspace(-.2,.3,19); corr=np.outer(load,load)+np.diag(1-load**2)
    model=ModelConfiguration(rate_params,discounts,CODES,factors,tuple(map(tuple,corr)),"CAD","ACT/365F")
    spots=tuple(FxSpotQuote(c,"CAD",SPOTS[c],"synthetic",ASOF) for c in CODES[1:])
    cp=HazardRateNodes("cp",ASOF,"ACT/365F",(ASOF,HORIZON),(.02,.02),"error","synthetic")
    own=HazardRateNodes("own",ASOF,"ACT/365F",(ASOF,HORIZON),(.01,.01),"error","synthetic")
    return CrossCurrencyLgmRequest(ValuationContext(ASOF,"CAD"),Portfolio(tuple(trades)),
        MarketInputs(ASOF,tuple(curves),{},"synthetic",index_conventions=DECLARATIONS),
        MarketConfiguration("ten-currency-derivatives",discounts,projections),
        model,NativeScenarioConfiguration((ASOF,date(2024,7,3),date(2024,9,3)),paths,42),
        NativeCreditConfiguration((NativeNettingCredit("net","cp",cp,own,.4,.4),)),spots)


def test_ten_currency_term_and_compounded_on_initial_independent_ql():
    req=request()
    paths,exposure,xva=run_cross_currency_lgm(req)
    marks=exposure.raw_cube.marks.array
    assert marks.shape[0]==20 and len(paths.rate_states)==10 and len(paths.fx_spots)==9
    assert np.isfinite(marks).all() and xva.cva>=0
    from ingot.conventions.calendars import resolve_calendar
    curves={c.curve_id:ql.DiscountCurve([ql.Date.from_date(d) for d,_ in c.knots],
              [v for _,v in c.knots],ql.Actual365Fixed()) for c in req.market.curves}
    with source_curve_ql_state(ASOF,at_par_coupons=False):
        for row,trade in enumerate(req.portfolio.trades):
            fixed,floating=trade.legs; code=fixed.currency
            proj=ql.YieldTermStructureHandle(curves[f"proj-{floating.index}"])
            disc=curves[f"disc-{code}"]
            index=_index(code,floating.index==ON[code],proj)
            # Explicit calendar tokens in source; independent QL coupons.
            schedule=ql.Schedule(ql.Date.from_date(fixed.start),ql.Date.from_date(fixed.end),
                ql.Period(fixed.tenor),resolve_calendar(fixed.calendar),ql.ModifiedFollowing,
                ql.ModifiedFollowing,ql.DateGeneration.Forward,False)
            dc=index.dayCounter()
            expected=0.
            for start,end in zip(list(schedule),list(schedule)[1:]):
                fc=ql.FixedRateCoupon(end,fixed.notional,fixed.fixed_rate,dc,start,end)
                if floating.index==ON[code]:
                    fl=ql.OvernightIndexedCoupon(end,floating.notional,start,end,index,1.,floating.spread,dayCounter=dc)
                else:
                    fl=ql.IborCoupon(end,floating.notional,start,end,index.fixingDays(),index,
                                     1.,floating.spread,dayCounter=dc)
                    fl.setPricer(ql.BlackIborCouponPricer())
                expected+=(fl.amount()-fc.amount())*disc.discount(end)*SPOTS[code]
            np.testing.assert_allclose(marks[row,:,0],expected,atol=2e-7,rtol=1e-10)


def _ccs(req):
    # A foreign/foreign resettable CCS with explicit zero-lag FX rate; two
    # different notionals share the same named quote/fixing, not reset amount.
    start=date(2024,6,3); mid=date(2024,7,3); end=date(2024,8,5)
    a,b="AUD","NZD"
    contracts=[]
    keys={}
    for number,foreign_amount in enumerate((700000.,1100000.)):
        trade_id=f"reset-{number}"
        coupons=[]; principal=[]
        for i,(s,e) in enumerate(((start,mid),(mid,end)),1):
            idx=_index(a,False,ql.YieldTermStructureHandle())
            fixing=idx.fixingDate(ql.Date.from_date(s)).to_date()
            reset=ResetNotional(a,foreign_amount,"FX-TEST-AUD-NZD","FX-TEST-AUD-NZD",s,b,a,b)
            keys[(reset.source_fx_index,s)]=s
            accrual=(e-s).days/365
            coupons.extend((CCSCoupon(trade_id,1,i,s,e,e,accrual,a,True,None,TERM[a],.001,
                        fixing,foreign_amount,None,None),
                            CCSCoupon(trade_id,2,i,s,e,e,accrual,b,False,.032,None,0.,None,
                        None,reset,None)))
            principal.extend((CCSPrincipalEvent(trade_id,2,f"{trade_id}:{i}:start","start",s,b,False,-1,None,reset),
                              CCSPrincipalEvent(trade_id,2,f"{trade_id}:{i}:end","end",e,b,False,1,None,reset)))
        principal.extend((CCSPrincipalEvent(trade_id,1,f"{trade_id}:a-start","start",start,a,True,-1,foreign_amount,None),
                          CCSPrincipalEvent(trade_id,1,f"{trade_id}:a-end","end",end,a,True,1,foreign_amount,None)))
        contracts.append(CCSContract(trade_id,"cp","net",tuple(coupons),tuple(principal),(a,b)))
    book=CCSContractBook(tuple(contracts),sha256(repr(contracts).encode()).hexdigest(),"b"*64)
    return NativeCcsComposition(req,book,keys,{})


def test_ten_currency_resettable_cross_foreign_shared_path_and_exact_observation():
    req=request(paths=8,forwards=True)
    first_credit=req.credit.netting_sets[0]
    second_credit=replace(first_credit,netting_set="second",counterparty="cp2",
                          counterparty_curve=replace(first_credit.counterparty_curve,obligor="cp2"))
    req=replace(req,portfolio=Portfolio(tuple(
        replace(t,netting_set="second",counterparty="cp2") if i%2 else t
        for i,t in enumerate(req.portfolio.trades))),
        credit=NativeCreditConfiguration((first_credit,second_credit)))
    comp=_ccs(req)
    market,marks,ccs=resolve_native_ccs_composition(comp)
    from ingot.scenario_pricing.ccs_lgm import price_ccs_lgm_paths
    ledger=price_ccs_lgm_paths(ccs)
    dates=market.paths.grid.calendar_dates
    for row in ledger.ledger:
        if row.kind!="principal" or row.currency!="NZD": continue
        source=next(f for c in comp.book.contracts for f in c.principal_events if f.event_id==row.flow_id)
        r=source.reset_notional
        fix_row=dates.index(r.fixing_date)
        expected=(source.leg_direction*r.foreign_amount
                  *market.paths.fx_spots["AUDCAD"][fix_row]/market.paths.fx_spots["NZDCAD"][fix_row])
        np.testing.assert_allclose(row.local_amount,expected,atol=1e-8,rtol=1e-12)
    np.testing.assert_allclose(marks["reset-1"],marks["reset-0"]*11/7,atol=2e-8,rtol=1e-11)
    # Independent reconstruction of both complete mark surfaces: use actual
    # path FX ratios, conditional bond queries and QuantLib index dates but
    # neither the CCS cashflow evaluator nor its backfill routines.
    def spot(code,day):
        return market.paths.fx_spots[code+"CAD"][dates.index(day)]
    def reset_amount(reset,day):
        fixing=reset.fixing_date
        evaluation=min(day,fixing)
        return (reset.foreign_amount*spot("AUD",evaluation)/spot("NZD",evaluation)
                *market.conditional_bond("AUD",evaluation,fixing)
                /market.conditional_bond("NZD",evaluation,fixing))
    for contract in comp.book.contracts:
        expected=np.zeros_like(marks[contract.trade_id])
        for i,day in enumerate(dates):
            for f in (*contract.coupons,*contract.principal_events):
                if f.payment_date<=day: continue
                notional=f.fixed_notional if f.reset_notional is None else reset_amount(f.reset_notional,day)
                if isinstance(f,CCSCoupon):
                    if f.index is None:
                        rate=f.fixed_rate
                    else:
                        index=_index("AUD",False,ql.YieldTermStructureHandle())
                        v=index.fixingCalendar().advance(ql.Date.from_date(f.fixing_date),index.fixingDays(),ql.Days)
                        m=index.maturityDate(v); dc=index.dayCounter().yearFraction(v,m)
                        evaluation=min(day,f.fixing_date)
                        proj=market.projection_curves[f.index].curve
                        rate=(market.conditional_bond("AUD",evaluation,v.to_date(),curve=proj)
                              /market.conditional_bond("AUD",evaluation,m.to_date(),curve=proj)-1.)/dc
                    amount=notional*f.accrual*(rate+f.spread)
                else:
                    amount=notional*f.leg_direction
                expected[i]+=((-1 if f.payer else 1)*amount*spot(f.currency,day)
                              *market.conditional_bond(f.currency,day,f.payment_date))
        np.testing.assert_allclose(marks[contract.trade_id],expected,atol=1e-8,rtol=1e-11)
    assert np.all(marks["reset-0"][-1]==0)
    paths,exposure,xva=run_native_ccs_composition(comp)
    assert paths.identity==market.paths.identity and xva.cva>=0
    assert set(xva.by_netting_set)=={"net","second"}
    assert exposure.raw_cube.marks.array.shape==(24,req.scenario.path_count,len(dates))
    for i,assignment in enumerate(comp.assignments):
        np.testing.assert_array_equal(exposure.raw_cube.marks.array[i],marks[assignment.trade_id].T)
    assert all(p.update_date==key[1] for key,p in ccs.fx_reset_backfills.items())
    with pytest.raises(ValueError,match="value dates"):
        replace(comp,fx_value_dates={})
