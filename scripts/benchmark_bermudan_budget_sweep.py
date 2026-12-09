"""Retrospective lower repricing budget sweep on the frozen 10k GSR experiment.

Reconstruct the original separate source folds and full holdout once, verifying
the previously recorded source digest and VaR/ES. The memo is a research oracle:
selectors see proxy scores, bounds and only the exact losses they request.
Replay time is NOT a fresh-pricing speed measurement. Full-reference timing
from the actual engine estimates the valuation portion of a future rerun.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from benchmark_bermudan_proxy import (
    CachedBook, STRESS, design, digest, draw, make_specs, scope, timed,
)
from ingot.market_risk.exact_reference import weighted_var_es
from ingot.market_risk.rank_refinement import refine_tail_risk

SIZES=(50,100,155,160,165,170,175,180,190,200,225,250,275,300,400,500,655)
CONFIDENCES=(.99,.999)

def reconstruct(original, destination):
    n=10000
    with scope():
        cache=CachedBook(make_specs())
        base=float(cache.mark(np.zeros(4)).sum())
        assert base==original["base"]
        def loss(rows):
            return np.asarray([base-cache.mark(z).sum() for z in rows])
        train=draw(256,701); cal=draw(256,702)
        hold=np.vstack([draw(n-len(STRESS),711+n),STRESS])
        assert digest(train)==original["train_digest"]
        assert digest(cal)==original["calibration_digest"]
        assert digest(hold)==original["cases"][str(n)]["scenario_digest"]
        eps=1e-3; eye=np.eye(4)*eps
        delta=(loss(eye)-loss(-eye))/(2*eps)
        train_y=loss(train); cal_y=loss(cal)
        proxies=[]; radii=[]
        for degree in (2,3):
            matrix=design(train,degree)
            coefs,_,rank,_=np.linalg.lstsq(matrix,train_y-train@delta,rcond=None)
            assert rank==matrix.shape[1]
            predict=lambda rows:rows@delta+design(rows,degree)@coefs
            radius=float(np.sort(np.abs(cal_y-predict(cal)))[254])
            assert radius==original["fits"][str(degree)]["radius"]
            proxies.append(predict(hold)); radii.append(radius)
        actual,wall=timed(lambda:loss(hold))
        for q in CONFIDENCES:
            risk=weighted_var_es(actual,np.ones(n),q)
            assert [risk.var,risk.expected_shortfall]==original["cases"][str(n)]["exact_risk"][str(q)]
        outside=(np.any(np.abs(hold)>np.max(np.abs(train),axis=0),axis=1) |
                 (np.linalg.norm(hold,axis=1)>np.max(np.linalg.norm(train,axis=1))))
        assert int(outside.sum())==original["cases"][str(n)]["mandatory"]
        assert outside[-len(STRESS):].all(), "explicit stress not within mandatory pool"
        np.savez_compressed(destination,holdout=hold,actual_losses=actual,proxies=np.asarray(proxies),
             radii=np.asarray(radii),outside=outside,exact_engine_seconds=np.asarray(wall))
        print("reconstructed frozen memo",destination,"engine seconds",wall,flush=True)

def sweep(original,memo):
    with np.load(memo,allow_pickle=False) as rows:
        hold,actual,proxies,radii,outside,wall=(rows[k] for k in (
            "holdout","actual_losses","proxies","radii","outside","exact_engine_seconds"))
    n=len(hold); ids=tuple(f"h-{n}-{i}" for i in range(n))
    lookup={name:i for i,name in enumerate(ids)}
    weights=np.ones(n)
    mandatory=np.flatnonzero(outside)
    seed={ids[i]:float(actual[i]) for i in mandatory}
    reference={q:weighted_var_es(actual,weights,q) for q in CONFIDENCES}
    for q,r in reference.items():
        assert [r.var,r.expected_shortfall]==original["cases"][str(n)]["exact_risk"][str(q)]
    assert digest(hold)==original["cases"][str(n)]["scenario_digest"]
    assert len(mandatory)==original["cases"][str(n)]["mandatory"]
    assert outside[-len(STRESS):].all()
    true_tail={q:set(np.flatnonzero(actual>=r.var)) for q,r in reference.items()}
    def exact_callback(chosen):
        # Only values explicitly requested are revealed to the selector.
        return [float(actual[lookup[k]]) for k in chosen]
    def select_proxy(pred,budget):
        indices=np.flatnonzero(~outside)
        chosen=indices[np.argsort(-pred[indices],kind="stable")[:budget-len(seed)]]
        return seed | {ids[i]:float(actual[i]) for i in chosen}
    def select_adaptive(pred,radius,q,budget,known,*,batch_size=128):
        result=refine_tail_risk(ids,pred-radius,pred+radius,exact_callback,
            confidence=q,weights=weights,assurance="statistical",batch_size=batch_size,
            max_reprices=budget-len(known),exact_losses=known)
        assert not result.is_certified
        return dict(result.exact_losses)
    def evaluate(pred,radius,known):
        indexes=np.array([lookup[k] for k in known],dtype=int)
        exact_ids=set(indexes)
        points=pred.copy(); points[indexes]=[known[k] for k in known]
        metrics={}
        for q,ref in reference.items():
            r=weighted_var_es(points,weights,q)
            inferred_tail=set(np.flatnonzero(points>=r.var))
            tail=true_tail[q]
            excluded=np.array(sorted(set(range(n))-exact_ids),dtype=int)
            worst_excluded=float(np.max(actual[excluded])) if len(excluded) else None
            metrics[str(q)]={
                "var":r.var,"es":r.expected_shortfall,
                "abs_var_error":abs(r.var-ref.var),"abs_es_error":abs(r.expected_shortfall-ref.expected_shortfall),
                "rel_var_error":abs(r.var-ref.var)/abs(ref.var),
                "rel_es_error":abs(r.expected_shortfall-ref.expected_shortfall)/abs(ref.expected_shortfall),
                "actual_tail_rows":len(tail),"actual_tail_recall":len(tail&exact_ids)/len(tail),
                "actual_tail_exact_count":len(tail&exact_ids),
                "actual_tail_all_repriced":tail<=exact_ids,
                "true_var_boundary":ref.var,"worst_excluded_exact_loss":worst_excluded,
                "excluded_loss_minus_true_var":None if worst_excluded is None else worst_excluded-ref.var,
                "actual_tail_not_repriced":len(tail-exact_ids),
                "proxy_inferred_tail_precision":len(tail&inferred_tail)/len(inferred_tail),
                "unrepriced_false_positive_tail":len(inferred_tail-tail-exact_ids),
            }
        return {"exact_count":len(known),"contradictions":int(np.sum(np.abs(actual[indexes]-pred[indexes])>radius)),
            "missed_stress_count":sum(i not in exact_ids for i in range(n-len(STRESS),n)),
            "estimated_valuation_seconds":len(known)*float(wall)/n,
            "metrics":metrics,"exact_ids_sha256":sha256("\n".join(sorted(known)).encode()).hexdigest()}

    result={"scope":"retrospective replay on original fixed 10k holdout; selection never sees unrevealed exact rows",
        "source_holdout_digest":digest(hold),"memo_sha256":sha256(Path(memo).read_bytes()).hexdigest(),
        "full_reference_seconds":float(wall),"mandatory_count":len(seed),"stress_count":len(STRESS),
        "reference":{str(q):[r.var,r.expected_shortfall] for q,r in reference.items()},
        "mandatory_tail_overlap":{str(q):len(set(mandatory)&tail) for q,tail in true_tail.items()},
        "oracle_minimum_total_for_all_true_tail":{str(q):len(set(mandatory)|tail) for q,tail in true_tail.items()},
        "results":{}}
    for degree,pred,radius in zip((2,3),proxies,radii,strict=True):
        budgets={}
        for budget in SIZES:
            row={"total_budget":budget,"total_fraction":budget/n}
            if budget<len(seed):
                row["status"]="infeasible: mandatory stress/envelope exact floor"
            else:
                start=perf_counter()
                # Simple ranking selects once for both confidence levels.
                simple=select_proxy(pred,budget)
                # Two separately budgeted interval runs; count their union if
                # both confidence levels need the result.
                a99=select_adaptive(pred,radius,.99,budget,seed)
                a999=select_adaptive(pred,radius,.999,budget,seed)
                combined=a99|a999
                micro99=select_adaptive(pred,radius,.99,budget,seed,batch_size=16)
                micro999=select_adaptive(pred,radius,.999,budget,seed,batch_size=16)
                # Shared fixed total budget: prioritize 99.9 first for 1/3 of
                # the discretionary budget, then refine 99 on remaining rows.
                first=select_adaptive(pred,radius,.999,len(seed)+(budget-len(seed))//3,seed)
                shared=select_adaptive(pred,radius,.99,budget,first)
                row.update(status="statistical_estimate_only",
                    proxy_rank=evaluate(pred,radius,simple),
                    adaptive99=evaluate(pred,radius,a99),
                    adaptive999=evaluate(pred,radius,a999),
                    adaptive_shared=evaluate(pred,radius,shared),
                    adaptive99_batch16=evaluate(pred,radius,micro99),
                    adaptive999_batch16=evaluate(pred,radius,micro999),
                    independent_adaptive_union=evaluate(pred,radius,combined),
                    replay_selection_seconds=perf_counter()-start)
            budgets[str(budget)]=row
        result["results"][str(degree)]=budgets
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original",type=Path,default=Path("docs/benchmark-results/bermudan-proxy-10k.json"))
    p.add_argument("--memo",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args(); original=json.loads(a.original.read_text())
    if not a.memo.exists():
        reconstruct(original,a.memo)
    result=sweep(original,a.memo)
    a.output.write_text(json.dumps(result,indent=2)+"\n")
    print("saved",a.output,flush=True)
if __name__=="__main__":main()
