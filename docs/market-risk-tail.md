# Market risk: exact scenario valuation, VaR and adaptive tails

**Start with [notebook 17](../notebooks/17_market_risk_and_adaptive_tail.ipynb).** It builds a synthetic three-currency portfolio, values exactly the same scenarios two ways, and shows how to find the loss tail without claiming certainty from a fitted model. No native ORE executable or external Fast Risk repository is required.

## What are we measuring?

At one valuation date, value the unshocked portfolio, then value it under each supplied physical market scenario. Convert both into the same reporting currency before taking the difference:

$$
L_i = V_0 - V_i.
$$

Positive loss is downside; a negative loss is a gain. The base is a separately identified valuation, **not** the first scenario. Even a zero-weight scenario is repriced in the full exact route and retains its receipt; it has no statistical influence on VaR or ES.

This is **P-measure market risk**, using specified physical shocks and weights. It is not the Q-measure risk-neutral path simulation used for XVA. Same-as-of market risk does not advance contract time, generate future fixings, infer a numeraire, or compute exposure/collateral/closeout. A labelled P batch is a distribution supplied by the caller, not a validated forecast of future returns.

### Weighted empirical VaR and ES

For nonnegative scenario masses $w_i$, let $W=\sum_i w_i>0$. At confidence $q\in(0,1)$, VaR is the smallest supplied loss $l$ whose cumulative mass reaches $qW$. Expected shortfall (ES) is the mean of the worst $(1-q)W$ mass. Discrete ES takes just the required fraction of the boundary atom. If the cumulative mass lands exactly on the VaR boundary, ES can start at the next larger loss.

A small example: losses −20, 0, 12, 40 with weights 1, 3, 4, 2 have 75% VaR = 12 and ES = (2 × 40 + 0.5 × 12) / 2.5 = 34.4. Gains are not floored at zero. Weights need not sum to one. `weighted_var_es` and adaptive refinement share the same exact empirical arithmetic: represented float64 weights are accumulated without floating-point CDF rank ambiguity, the confidence level uses its decimal spelling, and fractional-tail mass is reduced with one final rounding.

These are exact numbers for the specified **finite sample**, not statistical guarantees about the unknown population quantile. A 99.9% tail on 10,000 equal-weight samples comprises just ten observations; model and sampling uncertainty remain material.

## Three separate layers

| Layer | API | Boundary |
| --- | --- | --- |
| Physical market scenarios | `MarketShockBatch`, `ShockAxis` in `ingot.market_risk.shocks` | Ordered factor definitions, absolute or relative shocks, explicit same-as-of base levels, weights, currency and source receipt. No automatic raw-quote to built-node conversion. |
| Exact scenario values | `run_exact_market_risk` in `ingot.market_risk.exact_reference`; `prepare_batched_exact` and `run_batched_market_risk` in `ingot.market_risk.batched_exact` and `batched_bridge` | Generic external exact callback, or a source-bound prepared linear portfolio with bounded numerical slabs. All rows priced, no surrogate. |
| Risk and tail selection | `weighted_var_es`, `loss_risk_bounds`, `refine_tail_risk` | Signed-loss weighted empirical VaR/ES; optional selective exact repricing. Guarantee depends on evidence for the loss intervals, not the price of the callback. |

### Build a physical batch, then choose the exact route

Use full semantic `RiskFactorDefinition` objects: representation, units, currency and source key. An absolute rate shock of 0.0001 is one basis point in a decimal-rate coordinate; a relative FX shock of 0.01 multiplies the explicitly oriented quote by 1.01. Do not pass shock sizes as absolute levels. The batch binds the original factor and scenario order, separate base ID, weights and provenance into an immutable receipt.

The prepared path reuses existing resolved cashflow and interpolation geometry. Supported scope is local fixed/term-index IRS and future, physically deliverable FX forwards with one reporting-currency leg, explicit direct reporting spot quotes, and selected dated log-linear discount curves. Curve role aliases are authenticated, historical fixings remain fixed, and discount and projection clocks are independent. Rates are continuously compounded built zero-rate nodes, not raw curve quotes. No CCS, overnight-index swaps, nonlocal FX crosses, exercise, optionlets, model recalibration, or raw-quote bootstrap in this prepared route. It rejects unsupported source combinations and source-axis, currency, base or domain mismatches.

Notebook 17 constructs the typed `portfolio`, `context`, `market`, `market_configuration` and `spots`, then calls:

```python
from ingot.market_risk.batched_exact import prepare_batched_exact
from ingot.market_risk.batched_bridge import run_batched_market_risk

plan = prepare_batched_exact(
    portfolio=portfolio,
    context=context,
    market=market,
    market_configuration=market_configuration,
    spots=spots,
    settings=settings,
)
# Construct MarketShockBatch with the plan's complete physical definitions,
# explicit base levels, ordered scenario IDs and original weights.
risk = run_batched_market_risk(
    plan=plan,
    batch=batch,
    confidence_levels=(0.99, 0.999),
    workspace_bytes=4 * 1024**2,
    max_output_bytes=4 * 1024**2,
)
```

The workspace limit bounds transient numerical slab arrays; the output-byte limit bounds retained numeric NPV, loss and weight vectors, not all Python receipts, source data, geometry or reducer temporaries. For a different product or raw-quote market, provide an independent exact valuation callback via `run_exact_market_risk`. The caller must bind the portfolio, market dependencies, currency and receipt to each absolute physical mapping, rebuilding affected sources as needed. Do not use a built-in prepared plan through that value-only callback: use its typed bridge so source validation cannot be bypassed.

## When can we skip exact valuations?

Suppose each true scenario loss $L_i$ is known to lie inside a **genuine mathematical interval** $[\ell_i,u_i]$. Weighted VaR and ES are monotone in every loss. Thus computing each risk statistic on the lower and upper vectors gives bounds on the corresponding global risk statistic. Exact repricing of one scenario collapses only its interval. Rank refinement chooses the remaining positive-mass intervals able to change the current tail range. This is not simply sorting a proxy and pricing its top 1%.

`refine_tail_risk` takes ordered scenario IDs, lower and upper loss vectors, weights and a callback. The callback receives a tuple of unique original IDs and must return aligned exact losses. Tolerances are absolute widths in loss-currency units; `max_reprices` caps **new** exact scenarios, and `batch_size` bounds each callback. Pre-existing exact losses can be supplied separately; the caller is responsible for their source authenticity. The input arrays remain unmodified. Invalid/masked data, mismatched callbacks and contradicted hard intervals fail closed.

| `assurance` | Meaning of a result |
| --- | --- |
| `guaranteed` | Caller asserts real hard loss intervals. A result tagged `caller_guaranteed_intervals` is conditional on that assertion, even when the budget stops before the requested widths are achieved. A detected contradiction raises an error. |
| `statistical` | Estimated loss envelopes are indicative only. A budget-limited result is `statistical_estimate_only` even if its indicated width reaches zero. Contradictions invalidate the previous indicative envelope and are recorded. |
| Either, after all positive-mass losses are genuinely exact | `full_exact_weighted_reference`: no reliance on intervals for the weighted sample risk. For a funded statistical fallback, exact rows are priced once in bounded source-order slabs, with a final shared reducer rather than a sort after every small batch. |

A 99% empirical residual coverage estimate is neither a simultaneous guarantee over all scenario losses nor a certificate on a 99% or 99.9% rank. It may exclude the actual most adverse scenario. AAD delta and fitted curvature alone do not provide hard bounds. Use exact fallback when certainty within the finite sample is required.

## Recorded demonstrations and how to reproduce them

### Exact linear scenario pricing and an analytically bounded toy

At the notebook-17 checkpoint (9 December 2026), an Apple Silicon execution using Python 3.14.6, QuantLib 1.44 and NumPy 2.5.5 ran all 13 executable cells in a fresh Jupyter in-process kernel. Notebook outputs are retained as measured illustrations, not timing requirements.

| Teaching workload | Observed result |
| --- | --- |
| Six trades, three currencies, 17 factors, 36 resolved cashflow rows; 64 identical weighted scenarios | Ordinary independently rebuilt scalar pricing 63.943 s; cold typed batched pricing 0.0077 s, prepared reuse 0.0014 s. Maximum scenario NPV difference USD 1.11 × 10⁻⁹. The ordinary route includes isolated QuantLib coupon-worker process launches and repeated dated-curve/contract preparation; this is workflow overhead, **not** a pure numerical-speed or native ORE comparison. |
| Same prepared geometry, 10,000 identical scenarios | Prepared one-row loop 1.0163 s vs typed slabs 0.0595 s (17.1× in this run); all scenario PVs/losses and 99%/99.9% empirical tails reconciled. Both use the same prepared financial model. |
| 10,000 nonlinear synthetic losses with an analytic remainder bound | 99%: 109 exact rows; 99.9%: 12. Both VaR and ES equal the full exact reference. This tests the selection algorithm, not the availability of such bounds on real products. |
| Same nonlinear toy with an estimated ±1 envelope | 64-price budget: 43 observed contradictions and zero indicative VaR/ES width, still **uncertified**. Full fallback: 10,000 actual losses and 5,838 contradictions; exact reference. |

The toy uses $p=130x+40y$ and $L=p+4\sin(xy)$, so $[p-4,p+4]$ is a genuine bound by construction. The notebook is executable in a fresh standard Jupyter kernel; see the [notebook execution command](../notebooks/README.md#run-in-fresh-kernels).

### Research: AAD-informed nonlinear loss proxy

A separate optional **research prototype** (`ingot.market_risk.surrogate`) uses existing deterministic resolved NumPy product pricing and the actual Torch float64 NPV gradient. The loss anchor is `base PV - scenario PV`, so the first-order loss approximation is **minus** the NPV gradient dotted with physical shifts. A quadratic correction can be fitted in a reduced PCA subspace; its value and gradient at the base remain zero. This is fitted curvature, not an AAD Hessian or a new financial pricing model.

`ResolvedSurrogateBook` binds compatible resolved IRS, direct deliverable FX and normal-volatility cap/floor plans to one reporting market. `fit_gradient_loss_surrogate` receives disjoint equally weighted positive-mass training and calibration batches; `predict` rejects physical/ID overlap with those folds. The held-out candidate and its residual radius are statistical, not hard bounds. Rows outside the observed training envelope must be repriced exactly before selective ranking. The finite coordinate/radius envelope is a conservative extrapolation guard, not a proof of the full statistical support; being inside it is not a safety guarantee. `refine_surrogate_tail` uses statistical assurance, with full exact fallback by default or an explicitly limited budget; certification is possible only with the full exact weighted reference. Raw-quote calibration, shifted-Black/surface domains, other nonlinear instruments and XVA/model-path risk are not covered by this prototype.

The versioned benchmark uses 512 training, 256 calibration and separate 2,000/10,000 held-out rows, with one added stress outside the observed training envelope in each holdout. It compares exact source values with rank-0 AAD delta and fitted quadratic corrections, freezing the candidates before the holdout. Recorded CPU Torch 2.7.1/NumPy 2.1.1, one Torch thread, 10,000-row examples:

| Exact baseline and book | Rank-0 selective estimate | Interpretation |
| --- | --- | --- |
| Two linear trades, optimized exact typed slabs: 0.052 s | 690 exact rows, 0.200 s per tail run | Slabs win. Do not pay proxy overhead for already-cheap exact pricing. |
| Four trades (IRS, FX forward, long normal cap, short normal floor), 11 factors, existing resolved scalar NumPy exact baseline: 5.990 s | 698 exact rows (198 mandatory outside-envelope rows + 500 selective), 0.482 s at 99%, 0.514 s at 99.9% | Approx. 12.4× and 11.7× warm, respectively. Fit/calibration 0.161 s and Torch initialisation 0.551 s are separate; source prep ~0.004 s. |

In that particular frozen mixed cap/floor holdout, unrefined rank-0 proxy error was 2.06% VaR / 2.18% ES at 99%, and 3.32% / 6.23% at 99.9%. Selective point estimates subsequently matched both exact empirical risk values; every reference tail row was among the exact-priced rows, as checked **retrospectively**. Nevertheless the result was `statistical_estimate_only` at both levels. Fitted rank-6/11 corrections lowered some RMSEs but did **not** consistently improve the tail errors. No model was selected using the held-out results, and this example does not establish prospective accuracy, speed versus an optimized exact cap/floor slab engine, or ORE parity.

To reproduce the research comparison from this checkout (optional CPU Torch):

```sh
python -m pip install -e '.[aad,test]'
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/benchmark_market_risk_surrogate.py \
    --sizes 2000 10000 --output /tmp/ingot-market-risk-surrogate.json
python -m pytest -q tests/unit/market_risk
```

The JSON records source and fit identity, exact baseline, separate fit/prediction/refinement timings, error, outside-training-envelope counts, exact-price counts, tail recall and certification. It uses the committed synthetic fixture, not private data, stored prices or native ORE output.

**Engineering decision:** make full exact valuation cheaper first. Selective pricing is worth investigating for expensive products; it must be compared with the best available exact engine on the same scenarios, with fresh held-out accuracy, total cost including calibration, and explicit fallback. The existing ORE XML MarketRisk sensitivity and stress coverage is a different acceptance track, described in [current status](current-status.md). This P risk module and research example make no new ORE compatibility or production certification claim.
