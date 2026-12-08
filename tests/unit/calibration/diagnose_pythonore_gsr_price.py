"""Reproduce pinned PythonORE/GSR price diagnostics (Python only; no ORE binary).

Run with the task venv:
  PYTHONPATH=src python \
    tests/unit/calibration/diagnose_pythonore_gsr_price.py
"""
from __future__ import annotations


import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

PIN="e2dff507ce68d30a8f23aa067f4a7112270bf635"
SOURCE="src/pythonore/compute/lgm_calibration.py"

CHILD=r'''import importlib.util,json,math,sys
from datetime import date
import QuantLib as ql
from ingot.curve_views import ContinuousCurveView
from ingot.calibration import SwaptionQuote,SwaptionConvention,SwaptionModelProfile,compile_instrument,price_swaption_diagnostics
from ingot.simulation import LGMParams,LGM1F
path,pin,source_blob=sys.argv[1:4]
sp=importlib.util.spec_from_file_location("pinned_pythonore_lgm",path)
m=importlib.util.module_from_spec(sp);sys.modules[sp.name]=m;sp.loader.exec_module(m)
ref=ql.Date(11,3,2026);ql.Settings.instance().evaluationDate=ref
ql_curve=ql.YieldTermStructureHandle(ql.FlatForward(ref,.02,ql.Actual365Fixed()))
long=ql.SwapIndex("EUR-LONG",ql.Period("30Y"),2,ql.EURCurrency(),ql.TARGET(),ql.Period("1Y"),ql.ModifiedFollowing,ql.Thirty360(ql.Thirty360.BondBasis),ql.Euribor6M(ql_curve),ql_curve)
short=ql.SwapIndex("EUR-SHORT",ql.Period("1Y"),2,ql.EURCurrency(),ql.TARGET(),ql.Period("1Y"),ql.ModifiedFollowing,ql.Thirty360(ql.Thirty360.BondBasis),ql.Euribor3M(ql_curve),ql_curve)
vol=ql.ConstantSwaptionVolatility(ref,ql.TARGET(),ql.ModifiedFollowing,.008,ql.Actual365Fixed(),ql.Normal)
market=m.LgmMarketInputs(ql.SwaptionVolatilityStructureHandle(vol),long,short,ql_curve,ql_curve)
config=m.CurrencyLgmConfig.from_dict("EUR",{"calibration_type":"Bootstrap","volatility":{"calibrate":True,"type":"Hagan","param_type":"Piecewise","initial_values":[.01]},"reversion":{"calibrate":False,"type":"HullWhite","param_type":"Constant","initial_values":[.03]},"calibration_swaptions":[{"expiry":"1Y","term":"5Y","strike":"ATM"}]})
basket=m.build_lgm_swaption_basket(config,market);bi=basket[0];sw=bi.helper.swaption().underlying();sw.setPricingEngine(ql.DiscountingSwapEngine(ql_curve))
res=m.calibrate_lgm_currency(config,market);pt=res.points[0]
backend=m.QuantLibGsrCalibrationBackend(config,market,basket);gsr,_,vt,_,rt,_=backend._build_gsr();backend._run_calibration(gsr)
sigma=float(gsr.volatility()[0]);kappa=float(gsr.reversion()[0]);t=pt.expiry_time
raw_var=float(gsr.stateProcess().variance(0.,0.,t)); transformed_var=sigma*sigma*math.expm1(2*kappa*t)/(2*kappa) if kappa else sigma*sigma*t
alpha=float(res.volatility.values[0]);asof=date(2026,3,11)
def py(d):return date(d.year(),d.month(),d.dayOfMonth())
q=SwaptionQuote("EUR-1Yx5Y-ATM",py(bi.expiry_date),py(sw.startDate()),py(sw.maturityDate()),float(bi.atm_forward),float(bi.market_vol),payer=(sw.type()==ql.VanillaSwap.Payer))
def time_from_date(d):return (d-asof).days/365.
curve=ContinuousCurveView(reference_date=asof,day_counter="ACT/365F",interpolation="FlatForward",horizon=40.,
 provenance="pinned-pythonore-gsr-flat-2pct",time_from_date=time_from_date,
 _discount_time=lambda t:math.exp(-.02*t),interpolation_knots=((0.,1.),(40.,math.exp(-.8))))
profile=SwaptionModelProfile("EUR","TARGET","EUR-CMS-30Y","EUR-EURIBOR-6M")
conv=SwaptionConvention(profile=profile,fixed_frequency="1Y",business_day_convention="ModifiedFollowing",fixed_day_count="30/360 BOND BASIS",model_day_count="ACT/365F",smile_policy="flat_normal")
inst=compile_instrument(q,asof,curve,conv);params=LGMParams.constant(alpha=alpha,kappa=kappa,model_reference_date=asof,
 model_day_counter="ACT/365F",provenance="manual-pinned-gsr-diagnostic")
if (sw.type()==ql.VanillaSwap.Payer)!=q.payer: raise AssertionError("INGOT quote direction does not match the pinned basket")
if abs(inst.forward-float(bi.atm_forward))>1e-12 or abs(inst.annuity-float(bi.annuity))>1e-12: raise AssertionError("INGOT market forward/annuity do not match the pinned basket")
if len(inst.schedule.payment_dates)!=len(sw.fixedLeg()) or len(inst.floating_schedule)!=len(sw.floatingLeg()): raise AssertionError("INGOT schedule lengths do not match the pinned basket")
for actual,cf in zip(inst.schedule.payment_dates,sw.fixedLeg()):
 if actual!=py(cf.date()): raise AssertionError("INGOT fixed payment date does not match the pinned basket")
for actual,cf in zip(inst.floating_schedule,sw.floatingLeg()):
 coupon=ql.as_floating_rate_coupon(cf);index=coupon.index();fixing=coupon.fixingDate();value=index.valueDate(fixing);maturity=index.maturityDate(value)
 dates=(actual.accrual_start,actual.accrual_end,actual.fixing_date,actual.value_date,actual.index_maturity_date,actual.payment_date)
 reference=tuple(py(d) for d in (coupon.accrualStartDate(),coupon.accrualEndDate(),fixing,value,maturity,cf.date()))
 if dates!=reference: raise AssertionError("INGOT floating coupon dates do not match the pinned basket")
 if abs(actual.coupon_accrual-float(coupon.accrualPeriod()))>1e-14: raise AssertionError("INGOT floating accrual does not match the pinned basket")
def independent_truncated_gaussian(order=320,cutoff=10.):
 nodes,weights=__import__("numpy").polynomial.legendre.leggauss(order)
 zeta=alpha*alpha*t
 def H(u):return (1.-math.exp(-kappa*u))/kappa if kappa else u
 ht=H(t)
 def bond(d,z):
  h=H((d-asof).days/365.)
  return curve.discount_date(d)/curve.discount_date(q.expiry)*math.exp(-(h-ht)*math.sqrt(zeta)*z-.5*(h*h-ht*ht)*zeta)
 def signed(z):
  floating=0.
  for c in inst.floating_schedule:
   ratio=bond(c.value_date,z)/bond(c.index_maturity_date,z)
   floating+=((ratio-1.)/c.index_accrual*c.coupon_accrual+c.spread*c.coupon_accrual)*bond(c.payment_date,z)
  fixed=q.strike*sum(a*bond(p,z) for a,p in zip(inst.schedule.accrual_fractions,inst.schedule.payment_dates))
  return floating-fixed
 def discounted_payoff(z):
  x=math.sqrt(zeta)*z; signed_swap=signed(z)
  payoff=max(signed_swap if q.payer else -signed_swap,0.)
  numeraire=math.exp(ht*x+.5*ht*ht*zeta)/curve.discount_date(q.expiry)
  return payoff/numeraire
 left,right=-cutoff,cutoff; fleft,fright=signed(left),signed(right)
 if fleft*fright<0:
  lo,hi=left,right
  for _ in range(100):
   mid=(lo+hi)/2
   if signed(mid)*fleft>0:lo=mid
   else:hi=mid
  cut=(lo+hi)/2; segments=((left,cut),(cut,right))
 else:segments=((left,right),)
 px=0.
 for lo,hi in segments:
  zs=(lo+hi)/2+(hi-lo)*nodes/2
  vals=[discounted_payoff(float(z))*math.exp(-.5*z*z)/math.sqrt(2*math.pi) for z in zs]
  px+=(hi-lo)/2*float(__import__("numpy").dot(weights,vals))
 def sf(x):return .5*math.erfc(x/math.sqrt(2.))
 tail=0.
 def add_tail(coeff,a,b):
  nonlocal tail
  shift=a*math.sqrt(zeta)
  tail+=abs(coeff)*math.exp(.5*(shift*shift-b*zeta))*(sf(cutoff+shift)+sf(cutoff-shift))
 for c in inst.floating_schedule:
  hv=H((c.value_date-asof).days/365.); hm=H((c.index_maturity_date-asof).days/365.); hp=H((c.payment_date-asof).days/365.)
  coupon_scale=c.coupon_accrual/c.index_accrual
  add_tail(coupon_scale*curve.discount_date(c.value_date)*curve.discount_date(c.payment_date)/curve.discount_date(c.index_maturity_date),hv-hm+hp,hv*hv-hm*hm+hp*hp)
  add_tail(-coupon_scale*curve.discount_date(c.payment_date),hp,hp*hp)
  if c.spread:add_tail(c.spread*c.coupon_accrual*curve.discount_date(c.payment_date),hp,hp*hp)
 for accrual,pay in zip(inst.schedule.accrual_fractions,inst.schedule.payment_dates):
  hp=H((pay-asof).days/365.)
  add_tail(-q.strike*accrual*curve.discount_date(pay),hp,hp*hp)
 return px,tail
independent,tail=independent_truncated_gaussian()
public=price_swaption_diagnostics(inst,asof,curve,params,quadrature_order=320)
prices={}
for n in (64,256,3072,6144,12288):
 eng=ql.Gaussian1dSwaptionEngine(gsr,n,7.,True,False,ql_curve);bi.helper.setPricingEngine(eng);prices[str(n)]=float(bi.helper.modelValue())
if abs(public.price-prices["12288"])>1e-8: raise AssertionError("fixed-alpha GSR unit-price gate (1e-8) failed")
if abs(independent-public.price)>1e-8: raise AssertionError("independent truncated-Gaussian unit-price check failed")
if public.quadrature_error>1e-9 or public.discounted_tail_bound>1e-12 or tail>1e-12: raise AssertionError("LGM integration or weighted-tail gate failed")
fixed=[]
for cf in sw.fixedLeg():
 try: fixed.append({"pay":cf.date().ISO(),"amount":float(cf.amount()),"accrual_start":cf.accrualStartDate().ISO(),"accrual_end":cf.accrualEndDate().ISO(),"accrual":float(cf.accrualPeriod())})
 except Exception: fixed.append({"pay":cf.date().ISO(),"amount":float(cf.amount())})
floating=[]
for cf in sw.floatingLeg():
 try:
  coupon=ql.as_floating_rate_coupon(cf)
  fixing=coupon.fixingDate()
  index=coupon.index();value=index.valueDate(fixing);index_maturity=index.maturityDate(value)
  floating.append({"payment_date":cf.date().ISO(),"amount":float(cf.amount()),"rate":float(coupon.rate()),"accrual_start":coupon.accrualStartDate().ISO(),"accrual_end":coupon.accrualEndDate().ISO(),"fixing_date":fixing.ISO() if fixing else None,"value_date":value.ISO() if fixing else None,"index_maturity_date":index_maturity.ISO(),"accrual":float(coupon.accrualPeriod()),"index_accrual":float(index.dayCounter().yearFraction(value,index_maturity)) if fixing else None})
 except Exception: floating.append({"pay":cf.date().ISO(),"amount":float(cf.amount())})
compiled_floating=[{"accrual_start":c.accrual_start.isoformat(),"accrual_end":c.accrual_end.isoformat(),"fixing_date":c.fixing_date.isoformat(),"value_date":c.value_date.isoformat(),"index_maturity_date":c.index_maturity_date.isoformat(),"payment_date":c.payment_date.isoformat(),"coupon_accrual":c.coupon_accrual,"index_accrual":c.index_accrual} for c in inst.floating_schedule]
model=LGM1F(params);H_T=model.H(t);zeta=model.zeta(t); states=[]
state_dates=sorted({q.swap_start,q.swap_end,*inst.schedule.payment_dates,*[d for c in inst.floating_schedule for d in (c.value_date,c.index_maturity_date,c.payment_date)]})
for z in (-2.,0.,2.):
 x=math.sqrt(zeta)*z; N=math.exp(H_T*x+.5*H_T*H_T*zeta)/curve.discount_date(q.expiry)
 def bond(d):
  h=model.H((d-asof).days/365.);return curve.discount_date(d)/curve.discount_date(q.expiry)*math.exp(-(h-H_T)*x-.5*(h*h-H_T*H_T)*zeta)
 float_value=sum((((bond(c.value_date)/bond(c.index_maturity_date)-1.)/c.index_accrual*c.coupon_accrual+c.spread*c.coupon_accrual)*bond(c.payment_date)) for c in inst.floating_schedule)
 fixed_value=q.strike*sum(a*bond(p) for a,p in zip(inst.schedule.accrual_fractions,inst.schedule.payment_dates))
 signed=float_value-fixed_value;payoff=max(signed if q.payer else -signed,0.)
 states.append({"z":z,"x":x,"numeraire":N,"conditional_bonds":{d.isoformat():bond(d) for d in state_dates},"floating_leg_value":float_value,"fixed_leg_value":fixed_value,"payer_swap_value":signed,"receiver_payoff":payoff})
print(json.dumps({"pin":sys.argv[2],"source_blob":source_blob,"pythonore_engine_convention":"QuantLib Gaussian1dSwaptionEngine conditional floating-reset convention","swap_direction":"Payer" if sw.type()==ql.VanillaSwap.Payer else "Receiver","swap_fair_rate":float(sw.fairRate()),"swap_npv":float(sw.NPV()),"fixed_leg_npv":float(sw.legNPV(0)),"floating_leg_npv":float(sw.legNPV(1)),"pythonore_default_price":pt.model_value,"pythonore_target":pt.market_value,"pythonore_engine_prices":prices,"reported_alpha":alpha,"gsr_sigma":sigma,"kappa":kappa,"gsr_short_rate_variance":raw_var,"transformed_expiry_variance":transformed_var,"ingot_expiry_variance":zeta,"expiry":py(bi.expiry_date).isoformat(),"effective":py(sw.startDate()).isoformat(),"maturity":py(sw.maturityDate()).isoformat(),"forward_pythonore":bi.atm_forward,"forward_ingot":inst.forward,"annuity_pythonore":bi.annuity,"annuity_ingot":inst.annuity,"fixed_cashflows":fixed,"floating_cashflows":floating,"compiled_floating_schedule":compiled_floating,"ingot_independent_gaussian_price":independent,"ingot_independent_tail_bound":tail,"ingot_public_price":public.price,"ingot_public_quadrature_error":public.quadrature_error,"ingot_public_tail_bound":public.discounted_tail_bound,"conditional_bond_states":states},sort_keys=True))
'''

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--reference-repo", required=True,
                        help="historical PythonORE Git checkout at the diagnostic pin")
    args=parser.parse_args()
    repo=Path(args.reference_repo)
    found=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()
    if found!=PIN: raise SystemExit(f"reference checkout must be pinned at {PIN}, found {found}")
    source=subprocess.check_output(["git","-C",str(repo),"show",f"{PIN}:{SOURCE}"])
    source_blob=subprocess.check_output(["git","-C",str(repo),"rev-parse",f"{PIN}:{SOURCE}"],text=True).strip()
    with tempfile.TemporaryDirectory(prefix="ingot-lgm-ref-") as tmp:
        module=Path(tmp)/"lgm_calibration.py";module.write_bytes(source)
        env=os.environ.copy()
        project=Path.cwd()
        env["PYTHONPATH"]=str(project/"src")+(os.pathsep+env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        out=subprocess.check_output([sys.executable,"-c",CHILD,str(module),PIN,source_blob],cwd=project,env=env,text=True)
        print(out,end="")

if __name__=="__main__": main()
