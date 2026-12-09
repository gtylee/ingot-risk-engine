"""Repeated equal-budget native exact-swap PFE study, with disjoint references."""
from dataclasses import replace
from time import perf_counter

import numpy as np

from examples.native_exposure_sampling import exposure_request
from ingot import (
    PFE, DigitalCV, NominalMonteCarlo, DefensiveImportanceSampling, run,
)


def study(*, paths=512, pilot_paths=128, replicates=32, reference_paths=65_536):
    """Reference is the mean of two independent high-path empirical quantiles.

    Each MC replicate uses paths exact valuations; one run supplies both IS
    estimates using pilot_paths pilot + (paths-pilot_paths) production.
    Reference is evaluation-only and never available to policy or estimator.
    """
    request=exposure_request(
        paths=paths, measures=(PFE(quantile=.99),), credit=None,
        sampling=NominalMonteCarlo(),
    )
    net="legal-netting-set"
    references=[]
    for seed in (78931,78932):
        result=run(replace(request,paths=reference_paths,seed=seed))
        references.append(result.by_netting_set[net].pfe[0].values[1:-1])
    reference=np.mean(references,axis=0)
    if np.any(reference<=0):
        raise ValueError("benchmark needs positive PFE at selected live dates")
    rows=[]
    for seed in range(53002,53002+replicates):
        start=perf_counter()
        nominal=run(replace(request,seed=seed))
        mc_seconds=perf_counter()-start
        # Both importance estimators are obtained from ONE production cube.
        # We report their shared run time, not pretend to isolate each cost.
        start=perf_counter()
        both=run(replace(
            request,seed=seed,
            sampling=DefensiveImportanceSampling(nominal_weight=.5,pilot_paths=pilot_paths),
            measures=(PFE(quantile=.99),PFE(quantile=.99,method=DigitalCV())),
        ))
        both_seconds=perf_counter()-start
        assert nominal.sampling.total_valued_paths==both.sampling.total_valued_paths==paths
        estimates=(
            nominal.by_netting_set[net].pfe[0].values,
            both.by_netting_set[net].pfe[0].values,
            both.by_netting_set[net].pfe[1].values,
        )
        for name, values, elapsed in zip(("MC","IS","IS + call spread"),estimates,
                                        (mc_seconds,both_seconds,both_seconds)):
            for day, value, ref in zip(request.observation_dates[1:-1],values[1:-1],reference):
                rows.append(dict(method=name, seed=seed, date=day.isoformat(), paths=paths,
                                 pfe=float(value), reference=float(ref), error_pct=100*(value/ref-1),
                                 seconds=elapsed, ess=(paths if name=="MC" else both.sampling.effective_sample_size)))
    return {"reference_seeds":(78931,78932),"reference_paths_each":reference_paths,
            "reference_values":tuple(tuple(row) for row in references),
            "observations":tuple(d.isoformat() for d in request.observation_dates[1:-1]),
            "rows":tuple(rows)}


if __name__=="__main__":
    import json
    print(json.dumps(study(),indent=2))
