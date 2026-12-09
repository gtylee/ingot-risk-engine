"""Research-only price-proxy experiment on the existing INGOT GSR Bermudan route.

No model calibration or Q-measure exposure claim. Four physical P-factor
coordinates: parallel discount zero shift, slope, projection spread and
positive GSR sigma relative level. Hold-out exact source prices are never
used for training/selection. QuantLib cached instruments are accepted as
an exact comparator only after relinking agrees with fresh INGOT pricing.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from datetime import date
import json
from hashlib import sha256
from math import exp
from pathlib import Path
from time import perf_counter
import numpy as np
import QuantLib as ql
from ingot.products.bermudan_swaption import (
    BermudanUnderlying, BermudanSwaptionSpec, ExerciseFee, price_bermudan_swaption,
)
from ingot.market_risk.exact_reference import weighted_var_es
from ingot.market_risk.rank_refinement import refine_tail_risk

ASOF=date(2025,1,2)
REV=.03
POINTS=64
VOL=.010
COORDINATES=("parallel zero 60bp","10Y slope 35bp","named projection spread 25bp","log GSR sigma 25pct")
STRESS=np.array([[-4.,-.7,0.,-.8],[4.,1.,0.,-.5],[0.,-4.,4.,2.],[0.,4.,-4.,-2.],
                 [-2.,3.,-2.,2.],[2.,-3.,2.,-2.]])

def timed(fn):
    start=perf_counter(); out=fn(); return out,perf_counter()-start

@contextmanager
def scope():
    settings=ql.Settings.instance()
    old=settings.evaluationDate, ql.IborCoupon.usingAtParCoupons()
    try:
        settings.evaluationDate=ql.Date.from_date(ASOF)
        ql.IborCoupon.createIndexedCoupons()
        yield
    finally:
        settings.evaluationDate=old[0]
        (ql.IborCoupon.createAtParCoupons if old[1] else ql.IborCoupon.createIndexedCoupons)()

def make_specs():
    result=[]
    cal=ql.TARGET()
    # Fully resolved annual/6M schedules; before each selected future reset date.
    # Include amortization/percentage penalties, a payer and a receiver, and
    # a smaller short option. Named EURIBOR convention, no currency assumption in core.
    for name, years, start, strike, payer, amort, fee, long, nominal in (
        ("payer_1x5",5,date(2026,1,9),.026,True,False,0.,True,1e6),
        ("receiver_2x7_amort_fee",7,date(2027,1,11),.030,False,True,.001,True,1.3e6),
        ("short_payer_1x3_fee",3,date(2026,1,9),.032,True,False,.0007,False,.65e6),
    ):
        qstart=ql.Date.from_date(start); qend=cal.advance(qstart,ql.Period(years,ql.Years),ql.Unadjusted)
        def schedule(period):
            return ql.Schedule(qstart,qend,ql.Period(period),cal,ql.ModifiedFollowing,
                               ql.ModifiedFollowing,ql.DateGeneration.Forward,False)
        fixed,floating=schedule("1Y"),schedule("6M")
        fixed_not=tuple(nominal*(1-.7*i/(len(fixed)-2)) if amort else nominal
                        for i in range(len(fixed)-1))
        float_not=tuple(fixed_not[min(i//2,len(fixed_not)-1)] for i in range(len(floating)-1))
        rights=tuple(cal.advance(fixed[i],-2,ql.Days).to_date()
                     for i in range(min(len(fixed)-1,4)))
        underlying=BermudanUnderlying(start,qend.to_date(),payer,strike,fixed_not,float_not,
            ql.Euribor6M(),cal,fixed,floating,ql.Thirty360(ql.Thirty360.BondBasis),ql.Actual360())
        fees=(ExerciseFee(fee,"Percentage",currency="EUR"),) if fee else ()
        result.append((name,BermudanSwaptionSpec(underlying,rights,fees,long=long)))
    return tuple(result)

def market_curves(z):
    q=ql.Date.from_date(ASOF); dc=ql.Actual365Fixed()
    days=[q,*[q+ql.Period(y,ql.Years) for y in (1,2,5,10,30,60)]]
    t=np.array([dc.yearFraction(q,d) for d in days[1:]])
    # smooth bounded long-end slope; physical built dated zero level shocks.
    zero=.025 + .006*z[0] + .0035*z[1]*np.minimum(t/10.,1.)
    proj=zero + .002 + .0025*z[2]
    def build(rates):
        curve=ql.DiscountCurve(days,[1.,*(exp(-a*b) for a,b in zip(rates,t))],dc)
        curve.enableExtrapolation()
        return curve
    return build(zero),build(proj),VOL*exp(.25*z[3])

class CachedBook:
    """Independent QL object construction; definite source equality verified below."""
    def __init__(self, specs, probabilities=False):
        self.specs=specs
        disc,proj,vol=market_curves(np.zeros(4))
        self.discount=ql.RelinkableYieldTermStructureHandle(disc)
        self.project=ql.RelinkableYieldTermStructureHandle(proj)
        self.vol=ql.SimpleQuote(vol)
        self.model=ql.Gsr(self.discount,[],[ql.QuoteHandle(self.vol)],
                          [ql.QuoteHandle(ql.SimpleQuote(REV))])
        self.options=[]
        for _,spec in specs:
            u=spec.underlying
            index=u.index.clone(self.project)
            swap=ql.NonstandardSwap(ql.VanillaSwap.Payer if u.payer else ql.VanillaSwap.Receiver,
                list(u.fixed_notionals),list(u.floating_notionals),u.fixed_schedule,
                [u.fixed_rate]*len(u.fixed_notionals),u.fixed_day_counter,u.floating_schedule,index,
                [1.]*len(u.floating_notionals),[0.]*len(u.floating_notionals),u.floating_day_counter,
                False,False,ql.ModifiedFollowing)
            dates=[ql.Date.from_date(d) for d in spec.exercise_dates]
            exercise=ql.BermudanExercise(dates)
            if spec.exercise_fees:
                fraction=spec.exercise_fees[0].amount
                rebates=[-fraction*next(u.fixed_notionals[i] for i in range(len(u.fixed_schedule)-1)
                                         if u.fixed_schedule[i]>=d) for d in dates]
                exercise=ql.RebatedExercise(exercise,rebates,0,ql.NullCalendar(),ql.Unadjusted)
            option=ql.NonstandardSwaption(swap,exercise,ql.Settlement.Physical,ql.Settlement.PhysicalOTC)
            engine=ql.Gaussian1dNonstandardSwaptionEngine(self.model,POINTS,7.0,True,False,
                ql.QuoteHandle(),ql.YieldTermStructureHandle(),
                ql.Gaussian1dNonstandardSwaptionEngine.Naive if probabilities
                else ql.Gaussian1dNonstandardSwaptionEngine.NoProb)
            option.setPricingEngine(engine)
            self.options.append((option,1. if spec.long else -1.))
    def mark(self,z):
        disc,proj,vol=market_curves(z)
        self.discount.linkTo(disc)
        self.project.linkTo(proj)
        self.vol.setValue(vol)
        return np.array([sign*option.NPV() for option,sign in self.options],dtype=np.float64)
    def probabilities(self,z):
        vals=self.mark(z)
        return vals,[list(option.probabilities()) for option,_ in self.options]

def fresh(specs,z):
    disc,proj,vol=market_curves(z)
    return np.array([price_bermudan_swaption(spec,asof=ASOF,
        discount_curve=ql.YieldTermStructureHandle(disc),forwarding_curve=ql.YieldTermStructureHandle(proj),
        volatility=vol,reversion=REV,integration_points=POINTS).signed_pv for _,spec in specs])

def draw(count,seed):
    rng=np.random.default_rng(seed)
    z=rng.normal(size=(count,4))
    z[:,1]=.35*z[:,0]+np.sqrt(1-.35**2)*z[:,1]
    z[:,3]=-.25*z[:,0]+np.sqrt(1-.25**2)*z[:,3]
    return z

def digest(rows):
    return sha256(np.ascontiguousarray(rows,dtype="<f8").tobytes()).hexdigest()

def design(z,degree):
    sq=[z[:,i]*z[:,j] for i in range(4) for j in range(i,4)]
    # Anchored cubic residual: no intercept or linear terms; derivative at zero remains FD delta.
    if degree==3:
        sq.extend(z[:,i]*z[:,j]*z[:,k] for i in range(4) for j in range(i,4) for k in range(j,4))
    return np.column_stack(sq)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes",nargs="+",type=int,default=[2000,10000])
    parser.add_argument("--output",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    with scope():
        specs=make_specs()
        cached,compile_time=timed(lambda:CachedBook(specs))
        probe=np.vstack([np.zeros(4),draw(12,925),STRESS,np.zeros(4)])
        marks,t_cache=timed(lambda:np.array([cached.mark(z) for z in probe]))
        reference,t_fresh=timed(lambda:np.array([fresh(specs,z) for z in probe]))
        np.testing.assert_allclose(marks,reference,atol=2e-6,rtol=1e-11)
        print("probe rows",len(probe),"cached",t_cache,"fresh",t_fresh,
             "max",np.max(np.abs(marks-reference)),flush=True)
        if args.pilot: return
        train=draw(256,701); cal=draw(256,702)
        base=float(cached.mark(np.zeros(4)).sum())
        def losses(rows):
            return np.asarray([base-cached.mark(z).sum() for z in rows])
        eps=1e-3
        def fit_delta():
            eye=np.eye(4)*eps
            return (losses(eye)-losses(-eye))/(2*eps)
        delta,fd_time=timed(fit_delta)
        train_y,train_time=timed(lambda:losses(train))
        cal_y,cal_time=timed(lambda:losses(cal))
        # Predeclared candidates; no rank/degree tuning on held-out outcomes.
        models={}
        for degree in (1,2,3):
            start=perf_counter()
            if degree==1:
                def predict(rows): return rows@delta
            else:
                mat=design(train,degree)
                coeff,_,rank,_=np.linalg.lstsq(mat,train_y-train@delta,rcond=None)
                assert rank==mat.shape[1]
                def predict(rows,coeff=coeff,degree=degree): return rows@delta+design(rows,degree)@coeff
            radius=float(np.sort(np.abs(cal_y-predict(cal)))[254]) # ceil(257*.99)=255
            models[degree]=(predict,radius,perf_counter()-start)
        result={"scope":"GSR Gaussian1d nonstandard physical Bermudan, fixed reversion, scenario sigma, no recalibration",
            "coordinates":COORDINATES,"products":[{"name":n,"exercise_dates":[str(x) for x in s.exercise_dates],
            "payer":s.underlying.payer,"strike":s.underlying.fixed_rate,"long":s.long,"notionals":s.underlying.fixed_notionals,
            "fees":[f.amount for f in s.exercise_fees]} for n,s in specs],
            "quantlib":ql.__version__,"numpy":np.__version__,"integration_points":POINTS,
            "cached_compile_seconds":compile_time,"cached_probe_seconds":t_cache,
            "fresh_probe_seconds":t_fresh,"probe_rows":len(probe),
            "max_probe_trade_diff":float(np.max(np.abs(marks-reference))),"base":base,
            "fd_delta_loss":delta.tolist(),"fd_seconds":fd_time,"train_rows":len(train),
            "calibration_rows":len(cal),"training_seconds":train_time,"calibration_seconds":cal_time,
            "train_digest":digest(train),"calibration_digest":digest(cal),
            "fits":{d:{"radius":v[1],"regression_seconds":v[2],
                "cold_seconds":fd_time+cal_time+(train_time if d>1 else 0)+v[2]}
                for d,v in models.items()},"cases":{}}
        diag=CachedBook(specs,probabilities=True)
        probabilities=[]
        for label,z in [("base",np.zeros(4)),*[("stress-"+str(i),z) for i,z in enumerate(STRESS)]]:
            vals,probs=diag.probabilities(z)
            np.testing.assert_allclose(vals,cached.mark(z),atol=2e-6,rtol=1e-11)
            probabilities.append({"label":label,"coordinates":z.tolist(),"signed_pvs":vals.tolist(),"model_naive_exercise_probabilities":probs})
        result["exercise_diagnostics"]=probabilities
        # One small independent full fallback verifies that a statistical
        # envelope never supplies a certificate and all exact support is
        # repriced. This is deliberately not a timing comparison.
        validation=draw(128,7991)
        validation_ids=tuple(f"fallback-{i}" for i in range(len(validation)))
        validation_lookup=dict(zip(validation_ids,validation,strict=True))
        validation_actual=losses(validation)
        predict,radius,_=models[2]
        validation_pred=predict(validation)
        fallback=refine_tail_risk(validation_ids,validation_pred-radius,validation_pred+radius,
             lambda chosen:losses(np.array([validation_lookup[i] for i in chosen])),
             weights=np.ones(len(validation)),confidence=.99,assurance="statistical",batch_size=32)
        true_ref=weighted_var_es(validation_actual,np.ones(len(validation)),.99)
        assert fallback.full_exact_reference and fallback.reprice_count==len(validation)
        assert fallback.bounds.var_lower==fallback.bounds.var_upper==true_ref.var
        assert fallback.bounds.expected_shortfall_lower==fallback.bounds.expected_shortfall_upper==true_ref.expected_shortfall
        result["fallback_pilot"]={"rows":len(validation),"digest":digest(validation),
            "exact_count":fallback.reprice_count,"certification":fallback.certification,
            "var":true_ref.var,"es":true_ref.expected_shortfall}
        for n in args.sizes:
            hold=np.vstack([draw(n-len(STRESS),711+n),STRESS])
            ids=tuple(f"h-{n}-{i}" for i in range(n))
            lookup=dict(zip(ids,hold,strict=True))
            outside=(np.any(np.abs(hold)>np.max(np.abs(train),axis=0),axis=1) |
                     (np.linalg.norm(hold,axis=1)>np.max(np.linalg.norm(train,axis=1))))
            mandatory=tuple(ids[i] for i in np.flatnonzero(outside))
            actual,exact_time=timed(lambda:losses(hold))
            print("exact",n,exact_time,flush=True)
            exact_risk={q:weighted_var_es(actual,np.ones(n),q) for q in (.99,.999)}
            entry={"exact_seconds":exact_time,"mandatory":len(mandatory),"scenario_digest":digest(hold),
                   "exact_risk":{q:[r.var,r.expected_shortfall] for q,r in exact_risk.items()},
                   "fits":{}}
            for degree,(predict,radius,_) in models.items():
                pred,predict_time=timed(lambda:predict(hold))
                errors=np.abs(actual-pred)
                record={"predict_seconds":predict_time,"radius":radius,
                        "rmse":float(np.sqrt(np.mean(errors**2))),
                        "max_error":float(np.max(errors)),
                        "empirical_coverage_nonstress":float(np.mean(errors[:-len(STRESS)]<=radius)),
                        "stress_exact":actual[-len(STRESS):].tolist(),
                        "stress_proxy":pred[-len(STRESS):].tolist(),"tail":{}}
                for q,reference in exact_risk.items():
                    proxy=weighted_var_es(pred,np.ones(n),q)
                    def selected():
                        known=dict(zip(mandatory,losses(hold[outside]),strict=True))
                        return refine_tail_risk(ids,pred-radius,pred+radius,
                            lambda chosen:losses(np.array([lookup[i] for i in chosen])),
                            weights=np.ones(n),confidence=q,assurance="statistical",
                            exact_losses=known,max_reprices=min(n-len(mandatory),int(.05*n)),batch_size=128)
                    refined,rt=timed(selected)
                    points=pred.copy()
                    for i,val in refined.exact_losses: points[int(i.rsplit("-",1)[1])]=val
                    final=weighted_var_es(points,np.ones(n),q)
                    exact_ids=set(dict(refined.exact_losses))
                    tail_ids={i for i,l in zip(ids,actual,strict=True) if l>=reference.var}
                    record["tail"][q]={"proxy":[proxy.var,proxy.expected_shortfall],
                        "refined":[final.var,final.expected_shortfall],
                        "refined_abs_error":[abs(final.var-reference.var),abs(final.expected_shortfall-reference.expected_shortfall)],
                        "exact_count":len(exact_ids),"true_tail_recall":len(exact_ids&tail_ids)/len(tail_ids),
                        "refine_seconds":rt,"certification":refined.certification,
                        "contradictions":len(refined.contradicted_ids)}
                entry["fits"][degree]=record
                print("rank",degree,"n",n,"results",record["tail"],flush=True)
            result["cases"][n]=entry
            if args.output: args.output.write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(result,indent=2))
if __name__=="__main__": main()
