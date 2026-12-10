# Optional proxy-stratified PFE

**Walkthrough:** [notebook 18 — budgeted PFE sampling](../notebooks/18_budgeted_pfe_sampling.ipynb) Part I derives the proxy-stratified probability design, explains Black deltas and idealized frozen-VM closeout, demonstrates the typed exact callback, independently prices every nominal path and visualizes measured error/cost trade-offs. Part II is a separate example of likelihood-weighted importance sampling and a digital control on a typed LGM request; its unequal weighted paths do not use this guide’s finite-pool stratification estimator.

**Purpose:** reduce the number of expensive path revaluations required to
estimate a high exposure quantile. First score a large pool of cheap scenario
paths, then perform exact netting-set valuation on a random sample in *every*
proxy stratum. Low-score paths still have a chance of being priced, and only
the actual sampled exposure values enter the result.

This is a separate, explicitly requested estimator for one legal netting set,
one exposure date and, optionally, a closeout date. It neither changes the
ordinary full Monte Carlo exposure/XVA workflow nor silently replaces the
reported ORE-compatible PFE statistic. It does not estimate EPE/ENE, CVA/DVA,
credit or collateral mechanics, or supply an interval-certified PFE.

## Sampling and quantile contract

Bind a frozen population of $N$ **equally weighted** scenario trajectories,
with ordered source path IDs and an immutable scenario identity. Supply one
cheap score (e.g. a frozen or dynamic delta approximation) for every original
path, or explicitly supply one stratum label per path. Score rank cuts default
to 90%, 95%, 98%, 99%. The actual integer rank boundaries are floored; ties
retain original source path order, duplicate boundaries collapse, and all
resulting strata are nonempty. Explicit labels use first-occurrence order.

If stratum $h$ contains $N_h$ paths, allocate $n_h$ exact valuations
approximately equally across strata, respecting their capacity and
redistributing surplus. Each nonempty stratum must receive at least one.
The total exact budget has to lie between the number of nonempty strata and
$N$, inclusive. A PCG64 generator uses separate deterministic child streams
from the declared seed, drawing uniformly without replacement within each
stratum. The seed must be selected independently of the original path pool
and exact mark outcomes; no tuning the partition or allocations after seeing
sample valuations.

Let $V_i$ be the signed exact net exposure mark and $E_i = \max(V_i,0)$.
The selected IDs in stratum $h$ each receive design mass
$N_h/(N n_h)$. As a result the conditional finite-population CDF estimator is

$$
\widehat F(x) = \sum_h \frac{N_h}{N}
                 \frac{1}{n_h}\sum_{i\in S_h}\mathbf{1}\{E_i\leq x\},
\qquad
\widehat{\operatorname{PFE}}_q = \inf\{x:\widehat F(x)\geq q\}.
$$

For any *fixed* $x$, the CDF estimator is unbiased over the within-stratum
sampling design, irrespective of proxy quality, conditional on the frozen
population. The nonlinear inverse-CDF estimate need not be unbiased. Every
reported exposure is an exact callback result, not the proxy score or a
proxy-adjusted mark. Rational design masses are accumulated as exact integers
to preserve the left inverse at a tied probability boundary.

**This is not the existing ORE nearest-rank convention.** The ordinary
full-path engine uses zero-based $\lfloor q(N-1)+1/2\rfloor$; this optional
estimator uses the weighted left empirical inverse (equal-weight sorted index
$\lceil qN\rceil-1$). A census ($n_h=N_h$ for all strata) reproduces the
latter exactly, which can differ from nearest-rank PFE even when all marks
match. Do not use a census comparison to assert ORE report parity.

Unequal original path importance weights are **not** supported by this
first estimator. A weighted or shifted importance-sampling population is not
an equally weighted population; it needs a different inclusion-probability
design. No reweighting or measure change is inferred from scenario names.

## Explicit typed interface

The caller resolves the scenario trajectories, contractual histories and
financial exposure policy. For an ordinary exposure date the callback returns
the signed net mark for the requested paths. For a default/closeout pair it
must apply the complete selected collateral, pending transfer, exercise,
settlement, gap-flow, fixing and closeout history for those *same*
trajectories. Never re-simulate replacement paths or value trade exposures
independently before netting. The caller must supply raw or already
numeraire-deflated values consistently with the declared value basis and
source measure. The estimator does not discount or collateralize the marks.

For example, the following small synthetic example can run without a pricing
model. In a real run substitute the existing valuation callback for the
illustrative exact mark lookup:

```python
from datetime import date
from ingot.exposure.proxy_stratification import (
    ExposurePoint, prepare_proxy_stratification,
)
from ingot.exposure.proxy_stratified import (
    ExactPfeSample, ProxyStratifiedPfeRequest, estimate_proxy_stratified_pfe,
)
from ingot.scenario_identity import ScenarioIdentity

identity = ScenarioIdentity(
    run_id="illustrative-q-paths",
    base_currency="GBP",
    measure_currency="GBP",
    measure="risk_neutral",
    clock_reference_date=date(2025, 1, 2),
    day_counter="ACT/365F",
    path_ids=tuple(range(12)),
)
point = ExposurePoint(
    identity=identity,
    netting_set="illustrative-net",
    observation_date=date(2025, 7, 2),
    exposure_definition="signed-net-mark",
    value_basis="raw",
)
plan = prepare_proxy_stratification(
    point=point,
    proxy_id="frozen-delta-score",
    proxy_scores=[1, 4, -2, -1, 3, 8, 0, 1, 5, 11, 15, 12],
    stratum_cuts=(.5, .9),
)
request = ProxyStratifiedPfeRequest(
    stratification=plan,
    exact_budget=6,
    seed=450,
    confidence=.95,
)

def exact_value(requested_point, ordered_ids):
    # Demonstration only. Real callback prices only these source paths.
    exact_net_marks = (1, 5, -3, 1, 4, 7, -1, 1, 6, 12, 17, 11)
    return ExactPfeSample(
        point=requested_point,
        path_ids=ordered_ids,
        signed_marks=[exact_net_marks[i] for i in ordered_ids],
    )

receipt = estimate_proxy_stratified_pfe(request, evaluate_exact=exact_value)
print(receipt.pfe, receipt.exact_count, receipt.selected_ids)
print(receipt.probability_weights)  # exact Fraction values; sum to one
print(receipt.cdf_at(10.0))         # fixed-threshold diagnostic
```

The reusable plan snapshots the source proxy vector or labels, partitions
and actual path identity; the receipt records the source/plan digest,
seed, NumPy version, exact callback scope, selected IDs, stratum counts, signed
exact marks, probability masses and quantile convention. The callback is
called once with all selected IDs in declared order. Missing, duplicate,
reordered or source-incompatible marks are rejected, not replaced by proxies.
The receipt authenticates the supplied metadata and numeric values, not
whether the caller implemented the financial valuation correctly.

For a cheap linear proxy, `delta_proxy_scores` accepts aligned physical
factor changes `[path, factor]`, either frozen deltas `[factor]` or
path-dependent deltas `[path, factor]`, and a scalar/path-specific reference
mark. It returns the signed linear approximation or its optionally clipped
positive part. All units, horizon, factor orientation, delta source and
frozen collateral assumptions are the caller's responsibility. The helper
neither computes Greeks nor assumes a particular currency/model. At closeout,
using the state-dependent delta and moves over the gap can improve ranking
compared with a frozen delta, at the expense of computing those extra Greeks.

## Uncertainty and failure conditions

For a predetermined $x$, `receipt.cdf_at(x)` also reports the square root of
the conventional conditional design variance estimate

$$
\widehat{\operatorname{Var}}(\widehat F(x)) =
\sum_h \left(\frac{N_h}{N}\right)^2
 \left(1-\frac{n_h}{N_h}\right)\frac{s_h^2(x)}{n_h},
$$

where $s_h^2$ is the unbiased within-stratum sample variance of the CDF
indicator. A census stratum contributes zero; if a non-census stratum has
only one exact observation, the estimated standard error is unavailable.
A sampled stratum with all indicators equal can have zero *estimated*
variance despite uncertainty about unsampled paths.

This is **not** a confidence interval for PFE, and a CDF diagnostic evaluated
at the estimated PFE is not an independently predetermined threshold.
It excludes the Monte Carlo uncertainty of the original scenario pool,
model uncertainty, collateral policy and parameter error. Use independent
pool/draw replicates, preferably fresh population seeds, to assess quantile
accuracy. Check error vs full exact repricing on representative portfolios
and closeout dates and retain the full exact route for adverse stress or
inadequate proxy ranking. No hard exposure bound or guaranteed tail coverage
is implied. The current API handles just one fixed closeout date per
request; path-dependent closeout-date selection or independent multi-date
exposure profiles require separate validation and are not supplied here.

## Reproducible pilot: actual option repricing with a cheap delta proxy

The synthetic benchmark uses two correlated GBM assets, 2% flat rates,
25% volatility, 0.35 correlation; long nearer-strike/short farther-strike
calls on asset one and puts on asset two, with an offsetting fixed liability.
All positions are netted before taking positive exposure. The horizon is
2 January 2025 to 2 July 2025 (ACT/365F), maturity 2 January 2027; the second
case is an idealized 14-calendar-day closeout ending 16 July 2025, with
fully settled VM equal to the default mark, frozen over the gap and no gap
cashflows or remuneration. This is not a full CSA implementation or a
native ORE portfolio claim.

The fixed nominal pool comprises 50,000 independently generated paths
(seed 5501), with a separate larger 200,000-path reference draw (seed 79011).
For every sample budget and method, 100 independently seeded within-pool
draws use the exact same pool; no selection uses the held-back exact marks.
The simple MC comparison is uniform SRS without replacement on that pool.
The exact sample callback uses the existing shared INGOT Black kernel;
**every mark on the 50,000-path pool** is independently evaluated by
QuantLib 1.44 BlackCalculator. The maximum absolute discrepancy is
7.82e-14 for ordinary net marks and 7.46e-14 for closeout. Dynamic analytic
proxy deltas agree with QL on 128 paths within 5.55e-16. The larger independent
reference is produced by the same independently checked INGOT kernel.

99% PFE in synthetic USD units is 31.24045 for the ordinary pool and 5.79741
for the closeout pool; the larger independent values are 31.26396 and
5.71192 respectively. Results below are **relative RMSE (%) against the
fixed pool's exact left empirical PFE**, not against an unknown population
quantile:

| Exposure definition / sampling method | 100 exact | 250 exact | 500 exact |
| --- | ---: | ---: | ---: |
| Ordinary mark, uniform MC | 13.33 | 9.03 | 5.76 |
| Ordinary mark, frozen delta strata | 1.82 | 1.06 | 0.65 |
| Closeout, uniform MC | 21.88 | 15.02 | 9.72 |
| Closeout, frozen delta strata | 3.49 | 2.50 | 1.25 |
| Closeout, dynamic delta strata | 1.58 | 0.83 | 0.63 |

Pool Monte Carlo error matters: at 250 dynamic-delta exact closeout marks,
the RMSE rises to 1.75% against the independently generated larger draw.
The small fixed-pool bias at this budget (0.036%) does not establish
unbiased PFE on another portfolio or distribution. At the *fixed* true
pool quantile the empirical standard deviation of the CDF across 100 draws
is 0.00712 (uniform), 0.00120 (frozen) and 0.00045 (dynamic).

### Measured cost (same 50k pool, 250 exact prices)

| Route | Proxy | Plan | Warm sample incl. exact marks | Cold incl. proxy + plan |
| --- | ---: | ---: | ---: | ---: |
| Ordinary, frozen delta | 1.37 ms | 17.69 ms | 1.28 ms | 20.34 ms |
| Closeout, frozen delta | 0.70 ms | 16.38 ms | 2.11 ms | 19.19 ms |
| Closeout, dynamic delta | 19.11 ms | 16.36 ms | 2.12 ms | 37.58 ms |

The matched **full vectorized exact INGOT** route including empirical
quantile reduction took 78.63 ms (ordinary) and 161.64 ms (closeout).
Independent full scalar QL pricing alone took 323.22 and 649.86 ms
respectively. Dynamic closeout delivers about 4.30× cold and 76×
plan-reused warm speedup relative to the exact vectorized full closeout
reference, with 0.83% fixed-pool RMSE. Frozen closeout is cheaper cold,
but with 2.50% RMSE on this sample. Exact pricing for the 250 dynamic
sample accounts for 1.68 ms of its 2.12 ms warm cost. The 14.79 ms original
simulation cost is separate and shared by all these matched-pool timings.
These are measured single-machine NumPy times after imports, not universal
wall-clock claims, model calibration timings, or a full XVA speedup.

Reproduce the synthetic experiment using the normal NumPy/QuantLib
installation (no model fitting, Torch or external data needed):

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 python scripts/benchmark_proxy_stratified_pfe.py \
  --pool 50000 --reference 200000 --repeats 100 --budgets 100 250 500 \
  --output /tmp/proxy-stratified-pfe.json
python -m pytest -q tests/unit/exposure/test_proxy_stratified_pfe.py
```

The [actual benchmark receipt](benchmark-results/proxy-stratified-pfe.json)
records the source digests and clock, all methods, budgets, exact source
accuracy, RMSE and bias against both references, fixed-threshold CDF design
diagnostics, separate costs and complete first-draw selected IDs. There is
no new default CLI switch or exact oracle-cube dependency.

## Notebook execution evidence

The Part I proxy-stratification portion was first executed on 9 December 2026 (Python 3.14.6, QuantLib 1.44, NumPy 2.5.5): all 12 code cells passed and four charts rendered. The consolidated notebook was then executed with 17 code cells on 10 December 2026 (Python 3.12.13, QuantLib 1.44, NumPy 2.5.5). The latest budget-matched EPE/ES extension was executed on 10 December 2026 with all 19 code cells passing and six figures rendered (Python 3.13, QuantLib 1.38, NumPy 2.1.1); its isolated runner supplied a compatibility shim for an unused private QuantLib cap/floor import. The notebook does not invoke cap/floor pricing. Across these runs, the live 50,000-path source digest matched the archived source exactly; all independently priced closeout marks agreed within 7.46e-14 USD. The live 99% finite-pool PFE was 5.797408 USD versus 5.711916 USD in the larger independently seeded pool. One 250-price dynamic draw produced 5.7929 USD (−0.0774% vs pool); the 100-replicate error assessment in the benchmark is more informative than this one draw. Archived figures are used only in the comparative charts, never as pricing inputs.
