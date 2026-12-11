# Gaussian importance sampling for market-risk VaR and ES

## The purpose

Ordinary Monte Carlo spends most exact repricing effort on ordinary market
moves. A 99.9% tail estimate from 1,024 nominal draws is effectively relying
on about one tail observation. Importance sampling changes where we spend
that pricing effort, while retaining the **same target market distribution
and the same exact pricing function**.

This is a P-measure market-risk method. It is separate from XVA, PFE,
risk-neutral exposure simulation, and the existing adaptive rank-refinement
method. It does not automatically choose a production P model.

## Explicit model and proposal

The target model is a caller-defined vector of independent standard Gaussians
z, with a named loading matrix A mapping to physical market shocks, x = Az.
Absolute axes use base + x. Log-relative axes use base × exp(x), expressed
as expm1(x) in the existing relative-shock interface. There is no implicit
drift adjustment or historical covariance estimation. The immutable model
records the ordered, source-typed risk axis, physical base levels, reporting
currency, latent names, loading and provenance.

The proposal is a defensive mixture of identity-covariance Gaussians,

    q(z) = sum_k a_k N(z; mu_k, I),  sum_k a_k = 1.

The nominal target p is N(0, I). Exactly one component is unshifted.
The importance likelihood ratio is evaluated in log space:

    w(z) = p(z)/q(z)
         = exp(-logsumexp_k(log(a_k) + z·mu_k - ||mu_k||²/2)).

With a 20% nominal component, the mixture has full support and w <= 5.
The raw weights are positive, with expected value one, not normalized
probabilities. They are never clipped; unrepresentable numerical weights or
invalid physical target levels cause an explicit failure. We can compute
the ratio in latent space even if A is rank deficient: the expectation is
over z, and the same deterministic physical mapping/pricing follows under
either distribution. No physical-coordinate density Jacobian is needed.

A directional proposal can be fitted from independent central-difference
loss valuations at plus/minus one step along each latent coordinate. The
gradient is normalized and shifted Gaussian centres are chosen along this
direction at the requested nominal Gaussian quantiles. No evaluation-draw
tail information is used in this pilot. Its full cost is 2d scenario PVs and
one explicit base PV. The pilot is deterministic (no random pilot seed).
Proposal quality is not guaranteed: a directional pilot may be weak for
a multimodal, discontinuous or highly nonlinear loss surface. The nominal
component protects support, not the statistical quality of every estimate.

## Two different estimators

Suppose the ordered losses are actual base PV minus scenario PV, and the
rows are independent draws from the frozen proposal.

**Self-normalized:** use the existing weighted empirical distribution with
probabilities w / sum(w). This preserves the exact finite-distribution
weighted-rank and fractional ES convention.

**Direct likelihood-ratio:** estimate strict survival at any fixed threshold
v by S_hat(v) = sum(w × I(loss > v)) / n. Invert this monotone survival estimate
at alpha = 1 - confidence to obtain the smallest observed crossing loss.
For that finite-sample VaR v_hat, compute

    ES_hat = v_hat + sum(w × max(loss - v_hat, 0)) / (n × alpha).

This is equivalent to consuming the largest raw weight mass alpha × n,
including fractional mass at the threshold. A strict survival exactly equal
to alpha chooses the next lower observed VaR atom; the ES cutoff can then
be higher. Ties are handled without double-counting. If total raw LR mass
does not exceed alpha × n, the direct quantile has no finite identified
crossing and the estimator refuses to return one. The direct survival
estimate is not clamped to [0,1].

For a fixed threshold, the ordinary LR survival and excess estimates are
unbiased with exact likelihood ratios. **Neither plug-in VaR nor plug-in ES
is an unbiased finite-sample estimator in general.** They are consistent
under regular assumptions, not certified VaR bounds or guarantees of tail
coverage. Self-normalization may reduce bias or variance for some problems;
the direct estimator performed better in this specific experiment.

Both return global weight ESS and tail ESS, calculated from the actually
consumed fractional tail mass. At a tied boundary, allocate fractional
mass pro rata to all tied weights to make diagnostics permutation-invariant.
Also retain strict/inclusive survival at VaR, the ES cutoff, consumed-row
count and mean raw LR. These are diagnostics, not independent-equivalent
scenario counts or confidence intervals.

## Python entry point

A model owns the physical shock loading and the source identities. An
independent exact valuation callback is bound to the pricing plan. For
the native compiled rate/FX plan, the existing authenticated
run_batched_market_risk adapter supplies that callback:

```python
from ingot.market_risk.importance_sampling import (
    GaussianPhysicalModel,
    GaussianImportanceDraw,
    fit_gaussian_tail_pilot,
    directional_gaussian_mixture,
    estimate_draw_tails,
)
from ingot.market_risk.batched_bridge import run_batched_market_risk

# The caller supplies an ordered physical ShockAxis sequence, names and
# explicit loading matrix; the compiled plan owns the pricing economics.
model = GaussianPhysicalModel(
    latent_names=names,
    axes=axes,
    loading=loading,
    base_values=dict(zip(plan.factor_keys, plan.base_values, strict=True)),
    base_id="prior-close",
    reporting_currency=plan.reporting_currency,
    provenance="declared physical Gaussian assumptions",
)

def evaluate(batch):
    return run_batched_market_risk(plan=plan, batch=batch, confidence_levels=(0.99, 0.999))

pilot = fit_gaussian_tail_pilot(
    model=model, evaluate=evaluate, valuation_identity=plan.identity,
)
proposal = directional_gaussian_mixture(model=model, pilot=pilot, confidence_levels=(0.99, 0.999))
draw = GaussianImportanceDraw(model=model, proposal=proposal, count=4096, seed=12345)
result = evaluate(draw.batch)
tails = estimate_draw_tails(draw=draw, result=result, confidence_levels=(0.99, 0.999), method="direct")
```

The source-bound wrappers check the exact valuation batch digest, ordered
scenario IDs, base identity, denomination and original weights. The draw
records PCG64 seed, NumPy version in its identity, component membership,
immutable latent values and the actual physical batch. A proposal can also
be supplied with explicit means and mixture weights. Lower-level array
reducers accept genuine raw p/q and leave that statistical provenance to
the caller; never pass normalized probabilities to the direct estimator.

## Equal-price-budget experiment

The reproducible experiment is scripts/benchmark_gaussian_importance_sampling.py.
It uses notebook 17's actual compiled four-swap/two-forward portfolio
(three currencies, 17 physical factors and 36 cashflow rows), not a proxy
portfolio. The declared synthetic Gaussian loading has 21 latent factors.
Each scenario uses the existing exact pricing kernel. The mixture consists
of 20% nominal, 40% centred at the 99% latent quantile and 40% centred at
99.9% along the independent central-difference gradient direction.

The reference is two million separately seeded nominal exact valuations.
The 100 repeat evaluation trials have distinct seeds from the reference.
Nominal and tilted draws use paired trial seeds; no fitted sample is reused
as the evaluation sample. The pilot consumes 43 exact PVs (42 scenarios
plus a separate base). Although deterministic and reusable, its full cost
is charged to every tilted replicate, so the pricing budgets genuinely match.

| Total PV count | Strategy | Eval scenarios | 99% VaR RMSE | 99% ES RMSE | 99.9% VaR RMSE | 99.9% ES RMSE |
|---:|---|---:|---:|---:|---:|---:|
| 1,025 | nominal | 1,024 | 4.57% | 5.25% | 8.78% | 11.20% |
| 1,025 | tilted, self-normalized | 981 | 1.45% | 1.02% | 0.95% | 0.86% |
| 1,025 | tilted, direct | 981 | 0.90% | 0.56% | 0.68% | 0.68% |
| 4,097 | nominal | 4,096 | 2.52% | 2.82% | 4.44% | 5.12% |
| 4,097 | tilted, self-normalized | 4,053 | 0.69% | 0.48% | 0.47% | 0.62% |
| 4,097 | tilted, direct | 4,053 | 0.51% | 0.27% | 0.37% | 0.56% |

At the larger budget, observed nominal 99.9% reference-tail exceedances
increase from 4.2 to 1,161 per trial; the fractional consumed-tail ESS
increases from 4.18 to 570.61. The global ESS decreases from 4,096 to
1,103, which is the point: effort is concentrated in the relevant tail,
not in accurately reproducing the entire distribution. Mean raw LR is
0.99957, close to its theoretical expectation of 1. The larger-budget
direct 99.9% VaR/ES RMSE is approximately 12× and 9× smaller in this
experiment. Independent 100,000-draw reference blocks estimate its approximate Monte Carlo
standard errors; see the receipt. These are errors versus a finite Monte Carlo reference,
not production error guarantees nor a claim of a 12× wall-clock speedup.

The [actual research receipt](benchmark-results/gaussian-importance-sampling.json) records raw numerical results, reference uncertainty
diagnostics, independent seeds, exact compiled plan and model identities,
the source notebook hash, the loading and mixture parameters. It should
be read together with the analytic standard-normal VaR/ES and likelihood
ratio tests. Real portfolio distributions and alternative proposal
directions require separate out-of-sample validation.
