"""Research-only exact-first nonlinear bond market risk benchmark.

Same explicit source market transformations for public INGOT rebuilding,
independent cached/relinked QuantLib instruments, and derivative-free
anchored polynomial ranking. No lattice AAD, no production adapter or hard
rank bounds. All reported partial estimates remain statistical. Exact price
controls validate model/quote observers before selecting a cached lane.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
import QuantLib as ql

from ingot.market_risk.exact_reference import weighted_var_es
from ingot.market_risk.rank_refinement import refine_tail_risk
from scripts._cached_bond_reference import (
    CallableCase, CachedCallable, CachedConvertible, callable_case, convertible_case,
    native_settings,
)
from scripts.benchmark_market_risk_bond_proxy import features


def timed(action):
    start=perf_counter()
    result=action()
    return result,perf_counter()-start


def price_rows(evaluator,rows):
    """Actual serial native quote transfers and lattice calculations."""
    values=[]
    transfer=pricing=0.
    start=perf_counter()
    for row in rows:
        pv,t,p=evaluator.price_timed(row)
        values.append(pv)
        transfer+=t
        pricing+=p
    matrix=np.asarray(values,dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError("nonfinite exact native price")
    return matrix,{"wall_seconds":perf_counter()-start,
                   "market_transfer_seconds":transfer,"native_pricing_seconds":pricing,
                   "rows":len(rows)}


def digest(case,rows):
    return sha256(case.identity.encode()+np.asarray(rows,dtype="<f8").tobytes()).hexdigest()


def exact_tail(losses,levels=(.99,.999)):
    return tuple(weighted_var_es(losses,np.ones(len(losses)),level) for level in levels)


def tail_dict(risks):
    return {str(r.confidence):[r.var,r.expected_shortfall] for r in risks}


def source_controls(case):
    d=len(case.axes)
    rng=np.random.default_rng(392)
    return np.vstack((np.zeros((1,d)),np.eye(d),-np.eye(d),np.asarray(case.stress)[None,:],
                      np.zeros((1,d)),rng.normal(size=(48,d)),np.asarray(case.stress)[None,:],
                      np.zeros((1,d))))


def cache_candidates(case):
    controls=source_controls(case)
    reference,public_seconds=timed(lambda:np.asarray([case.public_price(row) for row in controls]))
    modes=("relink_model","rebuild_model") if isinstance(case,CallableCase) else ("observable_quotes",)
    candidates={}
    valid=[]
    for mode in modes:
        evaluator,setup_seconds=timed(lambda:CachedCallable(case,mode)
            if isinstance(case,CallableCase) else CachedConvertible(case))
        prices,timing=price_rows(evaluator,controls)
        max_error=float(np.max(np.abs(prices-reference)))
        parity=bool(np.allclose(prices,reference,atol=2e-7,rtol=1e-12))
        candidates[mode]={"setup_seconds":setup_seconds,**timing,
                          "max_public_trade_abs_error":max_error,"validated":parity}
        if parity:
            valid.append((timing["wall_seconds"],mode))
    if not valid:
        raise AssertionError("no independent cached exact model passed source controls")
    _,mode=min(valid)
    evaluator,setup_seconds=timed(lambda:CachedCallable(case,mode)
                                 if isinstance(case,CallableCase) else CachedConvertible(case))
    return evaluator,{"selected":mode,"controls":len(controls),"public_control_seconds":public_seconds,
                      "selected_fresh_setup_seconds":setup_seconds,"candidates":candidates}


def fit_proxy(case,evaluator):
    d=len(case.axes)
    train=np.clip(np.random.default_rng(15).normal(size=(128,d)),-3.8,3.8)
    cal=np.clip(np.random.default_rng(16).normal(size=(128,d)),-3.8,3.8)
    started=perf_counter()
    base,timing0=price_rows(evaluator,np.zeros((1,d)))
    anchor=float(base.sum())
    tr,timing_train=price_rows(evaluator,train)
    training_losses=anchor-tr.sum(axis=1)
    (coefficients,_,rank,_),regression_seconds=timed(
        lambda:np.linalg.lstsq(features(train),training_losses,rcond=None))
    if rank!=len(coefficients):
        raise ValueError("anchored polynomial design is rank deficient")
    values,timing_cal=price_rows(evaluator,cal)
    errors=np.abs(anchor-values.sum(axis=1)-features(cal)@coefficients)
    # ceil((128 + 1)*.99) = 128. Unweighted marginal diagnostic, not a
    # simultaneous prediction interval or guarantee of tail-rank correctness.
    radius=float(np.sort(errors)[127])
    fit_seconds=perf_counter()-started
    receipt={"anchor":anchor,"base_trade_npvs":base[0].tolist(),"fit_seconds":fit_seconds,
             "training":timing_train,"calibration":timing_cal,"anchor_timing":timing0,
             "regression_seconds":regression_seconds,"radius":radius,
             "training_digest":digest(case,train),"calibration_digest":digest(case,cal),
             "coefficients":coefficients.tolist()}
    return train,anchor,coefficients,radius,receipt


def partial_refinement(evaluator,rows,ids,anchor,prediction,radius,mandatory,oracle_risks,actual):
    # The prior holdout oracle is never used as a pricing cache. Cache solely
    # actual selected exact prices from one confidence for reuse by the
    # second confidence on this SAME immutable trial batch.
    coordinate={name:i for i,name in enumerate(ids)}
    exact_cache={}
    timings={"transfer_seconds":0.,"pricing_seconds":0.,"actual_calls":0,"cache_hits":0}
    def evaluate(names):
        result=[]
        for name in names:
            if name not in exact_cache:
                pv,t,p=evaluator.price_timed(rows[coordinate[name]])
                exact_cache[name]=anchor-float(np.sum(pv))
                timings["transfer_seconds"]+=t
                timings["pricing_seconds"]+=p
                timings["actual_calls"]+=1
            else:
                timings["cache_hits"]+=1
            result.append(exact_cache[name])
        return result

    started=perf_counter()
    fixed=dict(zip(mandatory,evaluate(mandatory),strict=True))
    mandatory_seconds=perf_counter()-started
    results={}
    for oracle in oracle_risks:
        risk=oracle.confidence
        t0=perf_counter()
        refined=refine_tail_risk(
            ids,prediction-radius,prediction+radius,evaluate,
            confidence=risk,weights=np.ones(len(ids)),assurance="statistical",
            exact_losses=fixed,max_reprices=min(len(ids)-len(mandatory),int(.05*len(ids))),
            batch_size=128)
        merged=prediction.copy()
        for name,loss in refined.exact_losses:
            merged[coordinate[name]]=loss
        point=weighted_var_es(merged,np.ones(len(ids)),risk)
        duration=perf_counter()-t0
        true_ids={name for name,loss in zip(ids,actual,strict=True) if loss>=oracle.var}
        selected=set(dict(refined.exact_losses))
        results[str(risk)]={
            "point":[point.var,point.expected_shortfall],
            "errors":[abs(point.var-oracle.var),abs(point.expected_shortfall-oracle.expected_shortfall)],
            "selected_count":len(selected),"actual_tail_recall":len(selected&true_ids)/len(true_ids),
            "seconds":duration,"certification":refined.certification,
            "contradictions":len(refined.contradicted_ids),
        }
    return {"both_confidence_seconds":perf_counter()-started,
            "mandatory_exact_seconds":mandatory_seconds,"mandatory_exact_count":len(mandatory),
            "unique_exact_calls":len(exact_cache),"timing":timings,"tails":results}


def full_fallback(evaluator,rows,ids,anchor,prediction,radius,actual_tail):
    # Explicitly fund a complete exact reference. One full support valuation
    # suffices for both tail levels; no need to repeat the expensive lattice.
    coordinate={name:i for i,name in enumerate(ids)}
    elapsed={"market_transfer_seconds":0.,"native_pricing_seconds":0.}
    def evaluate(names):
        values,timing=price_rows(evaluator,rows[[coordinate[name] for name in names]])
        elapsed["market_transfer_seconds"]+=timing["market_transfer_seconds"]
        elapsed["native_pricing_seconds"]+=timing["native_pricing_seconds"]
        return anchor-values.sum(axis=1)
    start=perf_counter()
    result=refine_tail_risk(ids,prediction-radius,prediction+radius,evaluate,
        confidence=.99,weights=np.ones(len(ids)),assurance="statistical",
        max_reprices=len(ids),batch_size=128,statistical_fallback=True)
    exact=dict(result.exact_losses)
    tails=exact_tail(np.asarray([exact[name] for name in ids]))
    wall=perf_counter()-start
    assert result.full_exact_reference and len(exact)==len(ids)
    for a,b in zip(tails,actual_tail,strict=True):
        np.testing.assert_allclose([a.var,a.expected_shortfall],[b.var,b.expected_shortfall],
                                   atol=2e-7,rtol=1e-12)
    return {"wall_seconds":wall,**elapsed,"exact_calls":len(exact),
            "certification":result.certification,"both_tails":tail_dict(tails)}


def convergence_probe(case):
    # Price at chosen finite resolution and at doubled resolution. This is
    # evidence of discretization sensitivity, NOT a converged lattice value.
    d=len(case.axes)
    rows=np.vstack((np.zeros((1,d)),np.eye(d)[0:1]*.5,np.asarray(case.stress)[None,:]))
    fine=(replace(case,model=replace(case.model,time_steps=2*case.model.time_steps))
          if isinstance(case,CallableCase) else replace(case,steps=2*case.steps))
    coarse_values=np.asarray([case.public_price(row) for row in rows])
    fine_values=np.asarray([fine.public_price(row) for row in rows])
    return {"coarse_steps":case.model.time_steps if isinstance(case,CallableCase) else case.steps,
            "fine_steps":fine.model.time_steps if isinstance(case,CallableCase) else fine.steps,
            "control_rows":rows.tolist(),"max_trade_abs_difference":float(np.max(np.abs(coarse_values-fine_values))),
            "max_portfolio_abs_difference":float(np.max(np.abs(coarse_values.sum(1)-fine_values.sum(1))))}


def benchmark_case(case,sizes,public_sample,fallback):
    with native_settings(case.asof):
        evaluator,cache=cache_candidates(case)
        train,anchor,coefs,radius,fit=fit_proxy(case,evaluator)
        print(f"{case.name}: cache {cache['selected']}, fit {fit['fit_seconds']:.3f}s",
              flush=True,file=sys.stderr)
        results={"currency":case.currency,"asof":case.asof.isoformat(),
                 "source_identity":case.identity,"source_axes":case.axes,
                 "source_trade_ids":[t.bond.trade_id for t in case.contracts],
                 "stress":case.stress,"steps":case.model.time_steps if isinstance(case,CallableCase) else case.steps,
                 "cache":cache,"fit":fit,"cases":{}}
        for n in sizes:
            d=len(case.axes)
            # Same seed 17 and appended stress as previous research for the
            # original 2,000 rows. 10,000 is a nested expansion of the iid
            # stream, not a second independent statistical validation trial.
            rows=np.clip(np.random.default_rng(17).normal(size=(n,d)),-3.8,3.8)
            rows[-1]=case.stress
            ids=tuple(f"holdout-{j}" for j in range(n))
            exact_prices,exact_timing=price_rows(evaluator,rows)
            actual=anchor-exact_prices.sum(axis=1)
            oracle_risks,reducer=timed(lambda:exact_tail(actual))
            actual_count=n if public_sample is None else min(public_sample,n)
            selected=np.linspace(0,n-1,actual_count,dtype=np.intp)
            independent,public_wall=timed(lambda:np.asarray(
                [case.public_price(rows[j]) for j in selected]))
            np.testing.assert_allclose(exact_prices[selected],independent,atol=2e-7,rtol=1e-12)
            assert selected[-1]==n-1  # independently reprice explicit stress.
            prediction,predict_seconds=timed(lambda:features(rows)@coefs)
            out=(np.any(np.abs(rows)>np.max(np.abs(train),axis=0),axis=1)
                 | (np.linalg.norm(rows,axis=1)>np.max(np.linalg.norm(train,axis=1))))
            mandatory=tuple(ids[j] for j in np.flatnonzero(out))
            proxy=exact_tail(prediction)
            refined=partial_refinement(evaluator,rows,ids,anchor,prediction,radius,
                                        mandatory,oracle_risks,actual)
            record={"scenario_digest":digest(case,rows),"exact_timing":exact_timing,
                    "exact_tail_reducer_seconds":reducer,"public_rebuild_rows":actual_count,
                    "public_rebuild_wall_seconds":public_wall,
                    "public_max_trade_abs_difference":float(np.max(np.abs(exact_prices[selected]-independent))),
                    "exact_tails":tail_dict(oracle_risks),"pure_proxy_tails":tail_dict(proxy),
                    "proxy_predict_seconds":predict_seconds,
                    "proxy_rmse":float(np.sqrt(np.mean((actual-prediction)**2))),
                    "proxy_nonstress_coverage":float(np.mean(np.abs(actual[:-1]-prediction[:-1])<=radius)),
                    "actual_stress_loss":float(actual[-1]),"proxy_stress_loss":float(prediction[-1]),
                    "refinement":refined}
            if fallback:
                record["funded_full_fallback"]=full_fallback(evaluator,rows,ids,anchor,prediction,radius,
                                                               oracle_risks)
            else:
                record["funded_full_fallback"]={"measured":False,
                    "reason":"avoid duplicating the already completed costly full exact lattice reference",
                    "full_exact_pricing_work_seconds":exact_timing["wall_seconds"]}
            results["cases"][n]=record
            print(f"{case.name} n={n}: public {actual_count}/{n} {public_wall:.3f}s, "
                  f"cached full {exact_timing['wall_seconds']:.3f}s, "
                  f"both-level refine {refined['both_confidence_seconds']:.3f}s "
                  f"unique exact {refined['unique_exact_calls']}/{n}",flush=True,file=sys.stderr)
        results["step_convergence_probe"]=convergence_probe(case)
        return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",choices=("callable","convertible","callable-multi","convertible-multi"),
                        required=True)
    parser.add_argument("--sizes",nargs="+",type=int,default=[2000,10000])
    parser.add_argument("--steps",type=int)
    parser.add_argument("--public-sample",type=int,
                        help="bound independently rebuilt public oracle rows for expensive books; default all")
    parser.add_argument("--skip-fallback",action="store_true")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    assert all(n>=2 for n in args.sizes)
    assert args.public_sample is None or args.public_sample>=2
    factory=callable_case if args.case.startswith("callable") else convertible_case
    case,source_seconds=timed(lambda:factory("multi" in args.case,args.steps))
    receipt=benchmark_case(case,args.sizes,args.public_sample,not args.skip_fallback)
    result={"quantlib":ql.__version__,"numpy":np.__version__,
            "source_preparation_seconds":source_seconds,
            "scope":"research-only synthetic deterministic P loss sample; actual finite-resolution native lattices, no AAD or hard intervals",
            "result":receipt}
    rendered=json.dumps(result,indent=2)
    args.output.write_text(rendered+"\n")
    print(rendered)


if __name__=="__main__":
    main()
