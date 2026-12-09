"""Predeclared independent validation of reduced Bermudan repricing budgets.

This script freezes the existing cubic anchor/model and its residual radius.
No threshold, model or policy is retuned on either new holdout. Each candidate
performs actual exact GSR valuations before the independent full reference.
The dual-tail policy shares a memo, not extra information between selectors.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
from math import ceil
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from benchmark_bermudan_proxy import (
    CachedBook, design, digest, draw, make_specs, scope, timed,
)
from ingot.market_risk.exact_reference import weighted_var_es
from ingot.market_risk.rank_refinement import refine_tail_risk

CONF=(.99,.999)
NEW_STRESS=np.array([[-4.5,-1.2,.5,-.9],[4.4,1.3,-.3,-.8],
    [0.,-4.6,4.2,2.4],[.3,4.5,-4.3,-2.4],[-2.4,3.6,-2.7,2.6],
    [2.3,-3.5,2.5,-2.2]])
SHIFT_MEAN=np.array([-1.4,.65,-.5,.8])
SHIFT_SCALE=np.array([1.25,1.25,1.3,1.2])
CASES=(("same_distribution_10000",10000,28741,False),
       ("shifted_regime_2000",2000,28742,True))
# Frozen from the original retrospective budget sweep; counts scale with N.
POLICIES=(("cubic_top_1_75pct_999",.0175,"top",(.999,)),
          ("cubic_dual_2_5pct_per_tail",.025,"dual",CONF),
          ("cubic_top_4pct_both",.04,"top",CONF))

def fit(original,book):
    base=float(book.mark(np.zeros(4)).sum())
    assert base==original["base"]
    train=draw(256,701); cal=draw(256,702)
    assert digest(train)==original["train_digest"]
    assert digest(cal)==original["calibration_digest"]
    def losses(rows):
        return np.asarray([base-book.mark(z).sum() for z in rows])
    eye=np.eye(4)*1e-3
    delta=(losses(eye)-losses(-eye))/(2e-3)
    train_y=losses(train); cal_y=losses(cal)
    mat=design(train,3)
    coefs,_,rank,_=np.linalg.lstsq(mat,train_y-train@delta,rcond=None)
    assert rank==mat.shape[1]
    def predict(rows):return rows@delta+design(rows,3)@coefs
    radius=float(np.sort(np.abs(cal_y-predict(cal)))[254])
    assert radius==original["fits"]["3"]["radius"]
    return base,train,predict,radius,losses

def case_rows(n,seed,shifted):
    rows=draw(n-len(NEW_STRESS),seed)
    if shifted: rows=rows*SHIFT_SCALE+SHIFT_MEAN
    return np.vstack((rows,NEW_STRESS))

def run_policy(policy,rows,ids,pred,radius,mandatory,losses):
    name,fraction,method,target_levels=policy
    n=len(rows); requested_target=ceil(Fraction(str(fraction))*n)
    target=max(requested_target,len(mandatory))
    index={key:i for i,key in enumerate(ids)}
    weights=np.ones(n)
    memo={}
    priced_calls=0
    def callback(keys):
        nonlocal priced_calls
        todo=tuple(k for k in keys if k not in memo)
        if todo:
            values=losses(np.asarray([rows[index[k]] for k in todo]))
            memo.update(zip(todo,map(float,values),strict=True))
            priced_calls+=len(todo)
        return [memo[k] for k in keys]
    start=perf_counter()
    seed=dict(zip(mandatory,callback(mandatory),strict=True))
    if method=="top":
        remaining=np.asarray([i for i,k in enumerate(ids) if k not in seed],dtype=int)
        chosen=remaining[np.argsort(-pred[remaining],kind="stable")[:target-len(seed)]]
        exact=dict(seed)
        extra=tuple(ids[i] for i in chosen)
        exact.update(zip(extra,callback(extra),strict=True))
        per_tail={}
    else:
        exact={}; per_tail={}
        # Each selector sees only mandatory values + its own requested rows;
        # the actual callback does not reprice a row already in shared memo.
        for q in CONF:
            refined=refine_tail_risk(ids,pred-radius,pred+radius,callback,
                confidence=q,weights=weights,assurance="statistical",
                batch_size=128,max_reprices=target-len(seed),exact_losses=seed)
            assert not refined.is_certified
            chosen=dict(refined.exact_losses)
            per_tail[str(q)]={"exact_count":len(chosen),
                "contradictions":len(refined.contradicted_ids)}
            exact.update(chosen)
        assert len(exact)<=len(seed)+2*(target-len(seed))
    elapsed=perf_counter()-start
    assert len(memo)==priced_calls==len(exact)
    assert memo==exact
    points=pred.copy()
    for k,v in exact.items():points[index[k]]=v
    risk={q:weighted_var_es(points,weights,q) for q in CONF}
    return {"name":name,"target_levels":target_levels,"requested_budget_per_pass":requested_target,
        "effective_budget_per_pass":target,"mandatory_count":len(mandatory),
        "budget_expanded_for_mandatory":target>requested_target,"actual_unique_exact_count":len(exact),
        "theoretical_max_unique_count":target if method=="top" else len(seed)+2*(target-len(seed)),
        "per_tail":per_tail,"warm_selected_pricing_seconds":elapsed,
        "certification":"statistical_estimate_only","risk":risk,"exact":exact,"points":points}

def compare(policy,ids,actual,pred,radius,reference,predict_seconds,fit_seconds,full_seconds):
    index={k:i for i,k in enumerate(ids)}
    exact={index[k] for k in policy["exact"]}
    selected=np.asarray(sorted(exact),dtype=int)
    assert all(actual[index[k]]==v for k,v in policy["exact"].items()), "cached valuation changed by order"
    excluded=np.asarray(sorted(set(range(len(ids)))-exact),dtype=int)
    worst=float(np.max(actual[excluded])) if len(excluded) else None
    metrics={}
    for q,ref in reference.items():
        r=policy["risk"][q]
        tail=set(np.flatnonzero(actual>=ref.var))
        predicted_tail=set(np.flatnonzero(policy["points"]>=r.var))
        errors=[abs(r.var-ref.var),abs(r.expected_shortfall-ref.expected_shortfall)]
        rel=[errors[0]/abs(ref.var),errors[1]/abs(ref.expected_shortfall)]
        metrics[str(q)]={"var":r.var,"es":r.expected_shortfall,"abs_errors":errors,"relative_errors":rel,
            "relative_gate_0_1pct":max(rel)<=.001,"actual_tail_rows":len(tail),
            "actual_tail_rows_exact":len(tail&exact),"actual_tail_recall":len(tail&exact)/len(tail),
            "all_actual_tail_rows_exact":tail<=exact,"worst_excluded_actual_loss":worst,
            "excluded_loss_minus_true_var":None if worst is None else worst-ref.var,
            "unrepriced_false_positive_proxy_tail":len(predicted_tail-tail-exact)}
    # Include prediction and common reducers in warm time; do not count oracle
    # inspection/statistics as part of a deployable approximate risk route.
    warm=policy["warm_selected_pricing_seconds"]+predict_seconds
    # Existing implementation precomputes the final point risk immediately
    # after selection timing; measure actual final reduction separately.
    _,reduce_seconds=timed(lambda:tuple(weighted_var_es(policy["points"],np.ones(len(ids)),q) for q in CONF))
    warm+=reduce_seconds
    return {**{k:v for k,v in policy.items() if k not in {"exact","points","risk"}},
        "exact_fraction":len(exact)/len(ids),
        "exact_ids_sha256":sha256("\n".join(sorted(policy["exact"])).encode()).hexdigest(),
        "missed_explicit_stresses":sum(i not in exact for i in range(len(ids)-len(NEW_STRESS),len(ids))),
        "contradictions":int(np.sum(np.abs(actual[selected]-pred[selected])>radius)),
        "warm_seconds_including_prediction_and_risk":warm,"cold_seconds_including_fit":warm+fit_seconds,
        "warm_speedup":full_seconds/warm,"cold_speedup":full_seconds/(warm+fit_seconds),
        "all_target_metrics_gate":all(metrics[str(q)]["relative_gate_0_1pct"] for q in policy["target_levels"]),
        "all_target_tail_ids_exact":all(metrics[str(q)]["all_actual_tail_rows_exact"] for q in policy["target_levels"]),
        "metrics":metrics}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original",type=Path,default=Path("docs/benchmark-results/bermudan-proxy-10k.json"))
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    original=json.loads(args.original.read_text())
    with scope():
        book,compile_seconds=timed(lambda:CachedBook(make_specs()))
        (base,train,predict,radius,losses),fit_seconds=timed(lambda:fit(original,book))
        result={"scope":"fresh predeclared validation, unchanged cubic fit and residual radius; statistical only",
            "base":base,"train_digest":original["train_digest"],"calibration_digest":original["calibration_digest"],
            "fit_seconds":fit_seconds,"compile_seconds":compile_seconds,"radius":radius,
            "new_explicit_stress":NEW_STRESS.tolist(),"shifted_mean":SHIFT_MEAN.tolist(),
            "shifted_scale":SHIFT_SCALE.tolist(),"cases":{}}
        for label,n,seed,shifted in CASES:
            rows=case_rows(n,seed,shifted)
            ids=tuple(f"{label}-{i}" for i in range(n))
            assert digest(rows)!=original["cases"]["10000"]["scenario_digest"]
            outside=(np.any(np.abs(rows)>np.max(np.abs(train),axis=0),axis=1) |
                     (np.linalg.norm(rows,axis=1)>np.max(np.linalg.norm(train,axis=1))))
            forced=outside.copy();forced[-len(NEW_STRESS):]=True
            mandatory=tuple(ids[i] for i in np.flatnonzero(forced))
            pred,pred_seconds=timed(lambda:predict(rows))
            print(label,"mandatory",len(mandatory),"start selected pricing",flush=True)
            runs=[]
            for p in POLICIES:
                run=run_policy(p,rows,ids,pred,radius,mandatory,losses)
                runs.append(run)
                print(label,run["name"],"exact",run["actual_unique_exact_count"],
                      "pricing",run["warm_selected_pricing_seconds"],flush=True)
            start=perf_counter()
            actual=losses(rows)
            reference={q:weighted_var_es(actual,np.ones(n),q) for q in CONF}
            full_seconds=perf_counter()-start
            entry={"seed":seed,"shifted":shifted,"scenario_digest":digest(rows),"rows":n,
                "explicit_stresses":len(NEW_STRESS),"envelope_exceptions":int(outside.sum()),
                "mandatory":len(mandatory),"exact_full_seconds":full_seconds,
                "reference":{str(q):[r.var,r.expected_shortfall] for q,r in reference.items()},
                "proxy_nonstress_coverage":float(np.mean(np.abs(actual[:-len(NEW_STRESS)]-pred[:-len(NEW_STRESS)])<=radius)),
                "proxy_rmse":float(np.sqrt(np.mean((actual-pred)**2))),
                "policies":{}}
            for run in runs:
                record=compare(run,ids,actual,pred,radius,reference,pred_seconds,fit_seconds,full_seconds)
                entry["policies"][run["name"]]=record
                print(label,run["name"],"target gate",record["all_target_metrics_gate"],
                      "membership",record["all_target_tail_ids_exact"],"errors",
                      {q:m["abs_errors"] for q,m in record["metrics"].items()},flush=True)
            result["cases"][label]=entry
            args.output.write_text(json.dumps(result,indent=2)+"\n")
    print("saved",args.output,flush=True)
if __name__=="__main__":main()
