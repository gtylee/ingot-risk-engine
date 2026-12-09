#!/usr/bin/env python3
"""Equal exact-pricing budget study for notebook 17's actual six-trade book.

The research model is a synthetic Gaussian loading, not a calibrated P model.
No approximation is used for any scenario PV. Reference and evaluation draws
use disjoint seeds; deterministic direction pilot is charged in every budget.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from ingot.market_risk.batched_bridge import run_batched_market_risk
from ingot.market_risk.batched_exact import reprice_batched_exact
from ingot.market_risk.empirical_tail import EmpiricalWeights
from ingot.market_risk.importance_sampling import (
    GaussianPhysicalModel, GaussianImportanceDraw, GaussianMixtureProposal,
    fit_gaussian_tail_pilot, directional_gaussian_mixture, estimate_draw_tails,
)
from ingot.market_risk.shocks import ShockAxis


LEVELS=(.99,.999)


def notebook_book(path):
    # Run only the existing typed book construction cells; no display,
    # plotting, benchmark, external service, or notebook-output dependency.
    raw=path.read_bytes()
    notebook=json.loads(raw)
    namespace={"display":lambda *_:None}
    imports="".join(notebook["cells"][1]["source"])
    imports=imports.split("plt.rcParams")[0]
    imports="\n".join(line for line in imports.splitlines()
                       if not line.startswith(("import matplotlib","import pandas","from IPython")))
    exec(compile(imports,str(path)+":imports","exec"),namespace)
    for index in (5,7):
        code="".join(notebook["cells"][index]["source"]).split("display(pd.DataFrame")[0]
        exec(compile(code,str(path)+f":cell-{index}","exec"),namespace)
    return namespace["plan"],sha256(raw).hexdigest()


def explicit_model(plan):
    definitions=plan.risk_axis.definitions
    currencies=tuple(sorted({d.currency for d in definitions}))
    n_groups=1+len(currencies)
    names=("common-rate",*(f"group:{ccy}" for ccy in currencies),
           *(f"idiosyncratic:{i}" for i in range(len(definitions))))
    loading=np.zeros((len(definitions),len(names)))
    axes=[]
    for i,definition in enumerate(definitions):
        group=1+currencies.index(definition.currency)
        fx=definition.key.kind=="FX_SPOT"
        axes.append(ShockAxis(definition,"relative" if fx else "absolute"))
        if fx:
            loading[i,group]=.04*.6
            loading[i,n_groups+i]=.04*.8
        else:
            loading[i,0]=.006*.7
            loading[i,group]=.006*.5
            loading[i,n_groups+i]=.006*.5
    return GaussianPhysicalModel(latent_names=names,axes=axes,loading=loading,
        base_values=dict(zip(plan.factor_keys,plan.base_values,strict=True)),
        base_id="notebook17-base",reporting_currency=plan.reporting_currency,
        provenance="notebook17 explicitly synthetic Gaussian factor loading")


def reference_losses(plan,model,count,seed):
    """Independent nominal reference with bounded public exact-repricing slabs."""
    rng=np.random.Generator(np.random.PCG64(seed))
    pieces=[]
    for start in range(0,count,10000):
        stop=min(start+10000,count)
        ids=tuple(f"reference:{start+i}" for i in range(stop-start))
        batch=model.shock_batch(rng.standard_normal((stop-start,model.dimension)),
            np.ones(stop-start),ids,provenance=f"nominal reference seed={seed}")
        assert batch.risk_axis==plan.risk_axis
        valued=reprice_batched_exact(plan,batch.scenario_ids,batch.factor_keys,
            batch.scenario_value_matrix(),base_id=batch.base_id,base_values=batch.base_array)
        pieces.append(valued.losses.array)
    return np.concatenate(pieces)


def run_experiment(plan,model,reference_count,repetitions,budgets):
    pilot_start=perf_counter()
    evaluate=lambda batch:run_batched_market_risk(plan,batch,LEVELS)
    pilot=fit_gaussian_tail_pilot(model,evaluate,valuation_identity=plan.identity)
    pilot_seconds=perf_counter()-pilot_start
    pilot_cost=pilot.total_pricings
    nominal=GaussianMixtureProposal.nominal(model)
    mixture=directional_gaussian_mixture(model,pilot,LEVELS)
    reference_start=perf_counter()
    reference=reference_losses(plan,model,reference_count,78911)
    dist=EmpiricalWeights.from_weights(len(reference)).ordered(reference)
    tails=[dist.tail(q) for q in LEVELS]
    truth=np.array([value for tail in tails for value in (tail.var,tail.expected_shortfall)])
    # Approximate independent-block Monte Carlo uncertainty in the finite
    # reference, not a certified interval or extrapolated production result.
    block_count=20 if len(reference)>=200000 else 2
    block_estimates=[]
    for block in np.array_split(reference,block_count):
        empirical=EmpiricalWeights.from_weights(len(block)).ordered(block)
        block_estimates.append([v for q in LEVELS for v in (
            empirical.tail(q).var,empirical.tail(q).expected_shortfall)])
    reference_se_pct=(100*np.std(block_estimates,axis=0,ddof=1)/np.sqrt(block_count)/truth).tolist()
    reference_seconds=perf_counter()-reference_start
    rows=[]
    for budget in budgets:
        # Both routes pay one base revaluation in run_batched_market_risk.
        # The nominal route gets those otherwise-pilot-priced scenarios too.
        if budget<=pilot_cost+1:
            raise ValueError("price budget cannot hold pilot plus independent evaluation sample")
        records={key:[] for key in ("plain","mixture_self_normalized","mixture_direct")}
        for r in range(repetitions):
            seed=446000+r
            for label,proposal,count in (("plain",nominal,budget-1),
                    ("mixture",mixture,budget-pilot_cost-1)):
                start=perf_counter()
                draw=GaussianImportanceDraw(model,proposal,count=count,seed=seed)
                result=evaluate(draw.batch)
                methods=("self_normalized",) if label=="plain" else ("self_normalized","direct")
                pricing_elapsed=perf_counter()-start
                for method in methods:
                    estimator_start=perf_counter()
                    estimates=estimate_draw_tails(draw,result,LEVELS,method=method)
                    elapsed=pricing_elapsed+perf_counter()-estimator_start
                    key="plain" if label=="plain" else f"{label}_{method}"
                    values=[v for e in estimates for v in (e.risk.var,e.risk.expected_shortfall)]
                    records[key].append(dict(
                        values=values,draws=count,mean_weight=estimates[0].mean_weight,
                        ess=estimates[0].weight_effective_sample_size,
                        tail_ess=[e.tail_effective_sample_size for e in estimates],
                        tail_count=[e.tail_count for e in estimates],
                        reference_exceedances=[int(np.count_nonzero(result.losses>t.var)) for t in tails],
                        seconds=elapsed+(pilot_seconds if label=="mixture" else 0.),
                    ))
        for strategy,samples in records.items():
            vals=np.array([row["values"] for row in samples])
            error=(vals-truth)/truth
            rows.append(dict(pricing_budget=budget,strategy=strategy,
                n_evaluation_draws=samples[0]["draws"],
                rmse_pct=(100*np.sqrt(np.mean(error**2,axis=0))).tolist(),
                bias_pct=(100*np.mean(error,axis=0)).tolist(),
                mean_likelihood_ratio=float(np.mean([row["mean_weight"] for row in samples])),
                mean_global_ess=float(np.mean([row["ess"] for row in samples])),
                mean_tail_ess=np.mean([row["tail_ess"] for row in samples],axis=0).tolist(),
                mean_tail_count=np.mean([row["tail_count"] for row in samples],axis=0).tolist(),
                mean_reference_exceedances=np.mean([row["reference_exceedances"] for row in samples],axis=0).tolist(),
                mean_seconds=float(np.mean([row["seconds"] for row in samples])),
            ))
            print(rows[-1],flush=True)
    return dict(reference=truth.tolist(),reference_count=reference_count,
        reference_seed=78911,reference_seconds=reference_seconds,
        reference_block_se_pct=reference_se_pct,reference_block_count=block_count,
        repetitions=repetitions,evaluation_seed_start=446000,
        price_budget_includes_pilot=True,pilot_cost=pilot_cost,pilot_seconds=pilot_seconds,
        pilot_seed=pilot.seed,pilot_scheme="deterministic independent central differences",
        pilot_identity=pilot.identity,pilot_batch_digest=pilot.source_batch_digest,
        proposal_identity=mixture.identity,proposal_probabilities=mixture.probabilities,
        mixture_means=mixture.means.tolist(),target_model_identity=model.identity,plan_identity=plan.identity,
        model_loading=model.loading.tolist(),latent_names=model.latent_names,rows=rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--notebook",type=Path,default=Path(__file__).resolve().parents[1]/
                        "notebooks"/"17_market_risk_and_adaptive_tail.ipynb")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--reference-count",type=int,default=2_000_000)
    parser.add_argument("--repetitions",type=int,default=100)
    parser.add_argument("--budgets",type=int,nargs="+",default=(1025,4097))
    args=parser.parse_args()
    if args.repetitions<2 or args.reference_count<10000:
        raise ValueError("research study requires multiple independent trials and >=10000 reference draws")
    plan,notebook_hash=notebook_book(args.notebook)
    result=run_experiment(plan,explicit_model(plan),args.reference_count,args.repetitions,args.budgets)
    result.update(notebook_sha256=notebook_hash,n_trades=len(plan.trade_ids),
                  n_risk_factors=len(plan.factor_keys),cashflow_rows=plan.cashflow_count,
                  numpy_version=np.__version__,scope="synthetic P Gaussian loading; exact six-trade book")
    args.output.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
