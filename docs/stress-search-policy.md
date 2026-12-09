# Optional budgeted stress search

The stress domain specifies allowable physical movements; the search strategy
is independent of that definition. An optional budgeted search can help when
each exact revaluation is expensive. It does not change the market model, the
portfolio, or the economic definition of loss.

```python
from ingot.stress.search_policy import (
    StressSearchPolicy,
    search_batched_with_policy,
)

result = search_batched_with_policy(
    domain=domain,
    prepared=prepared_market,
    policy=StressSearchPolicy(
        strategy="balanced_proxy",
        training_count=32,
        holdout_count=8,
        verify_count=8,
        adaptive_count=8,
        seed=74511,
    ),
)

if result.status == "complete":
    print(result.selected.loss)
    print(dict(result.exact_counts_by_stage))
else:
    print(result.failure_reason)
```

The example uses the authenticated batched exact plan from the same compiled
market. Every valuation receipt binds the domain, pricing plan, fidelity,
reporting currency, requested movements and actual physical factor levels.
A separate external callback interface exists for caller-attested exact
valuations; it does not authenticate external pricing engines.

The default proxy buys 57 actual valuations: one unshocked base, 32 training
marks, eight frozen holdout marks, eight independent exact candidate checks and
eight adaptive checks. The holdout is excluded from training and adaptive
proposal anchors; its error diagnostics choose a simple candidate model.
All successfully evaluated feasible points, including holdout, can establish
the reported worst observed loss. The search rejects duplicate physical levels,
records every callback attempt including failures and never reports a proxy
prediction as an exact loss. No global optimum or confidence bound is claimed.

The surrogate is NumPy-only: ridge-regularized linear, diagonal quadratic and dense quadratic
models are compared on holdout error (dense quadratic only through 31 effective
dimensions). The balanced design must span the effective
feasible dimension. The default 32 training marks allow at most 31 effective
dimensions; higher dimensions need an explicit larger label count, up to 64
effective dimensions, or the direct strategy. Singular covariance and equality
constraints restrict the directions; they do not create additional risk factors.

For cheaper exact pricing or reverse stress, select
`StressSearchPolicy(strategy="direct_exact", max_exact_valuations=57)`.
This spends its entire cap on observed exact marks and local exact refinement.
Reverse stress selects the least severe evaluated scenario that meets the loss
target, not a proof of minimum severity. An incomplete search is not a
successful exhaustive search even when it has usable partial observations.

A separate research benchmark script,
`scripts/benchmark_stress_policy_legacy_ball.py`, compares the proposal algorithm
against existing native callable/convertible pricing in the legacy latent
unit-ball experiment. It explicitly does not claim that those research factors
are a compiled physical stress domain or that its results generalize to all
portfolios. A pricing refinement at another fidelity requires a separate
source-bound run; do not silently compare or mix losses across fidelities.

## Callable, convertible and equity-option portfolios

Use the existing typed nonlinear pricing source, without adapting the
financial model to the proxy:

```python
from ingot.stress import StressSearchPolicy, search_nonlinear_with_policy

result = search_nonlinear_with_policy(
    domain=nonlinear_domain,
    prepared=prepared_nonlinear_market,
    policy=StressSearchPolicy(strategy="balanced_proxy"),
)
```

The prepared market is obtained from
`ingot.stress.pricing_plan.prepare_nonlinear_stress_market`. The search validates
the source and returns exactly priced marks at the plan's numerical fidelity
(including the actual lattice step counts), in its reporting currency and
signed trade order. The policy budget counts invocations within the search,
including the base mark and failures; the previous preparation-time validation
mark and any independent audit repricings are separate calls. A finer lattice
requires its own prepared source, compiled domain and run. Do not interpret
a coarse winner as the proven fine-fidelity worst stress.
