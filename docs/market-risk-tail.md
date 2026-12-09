# Market risk: exact scenario valuation, VaR and adaptive tails

**Start with [notebook 17](../notebooks/17_market_risk_and_adaptive_tail.ipynb).** It builds a synthetic three-currency portfolio, values exactly the same scenarios two ways, shows how to find the loss tail without claiming certainty from a fitted model, and compares ordinary with likelihood-ratio-weighted Gaussian sampling at equal exact pricing budgets. No native ORE executable or external Fast Risk repository is required.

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
| Exact scenario values | `run_exact_market_risk` in `ingot.market_risk.exact_reference`; `prepare_batched_exact` and `run_batched_market_risk` in `ingot.market_risk.batched_exact` and `batched_bridge` | Generic external exact callback, or a source-bound prepared IRS/FX/flat-normal-optionlet portfolio with bounded numerical slabs. All rows priced, no surrogate. |
| Risk and tail selection | `weighted_var_es`, `loss_risk_bounds`, `refine_tail_risk` | Signed-loss weighted empirical VaR/ES; optional selective exact repricing. Guarantee depends on evidence for the loss intervals, not the price of the callback. |

### Build a physical batch, then choose the exact route

Use full semantic `RiskFactorDefinition` objects: representation, units, currency and source key. An absolute rate shock of 0.0001 is one basis point in a decimal-rate coordinate; a relative FX shock of 0.01 multiplies the explicitly oriented quote by 1.01. Do not pass shock sizes as absolute levels. The batch binds the original factor and scenario order, separate base ID, weights and provenance into an immutable receipt.

The prepared path reuses existing resolved cashflow and interpolation geometry:

- Local fixed/term-index IRS and future, physically deliverable FX forwards with one reporting-currency leg.
- Local single-strike term-index caps and floors with explicit **positive flat normal optionlet volatility**. Foreign-currency swaps and optionlets can be converted using an explicit direct reporting-currency spot quote in either orientation.
- Selected dated log-linear curves. Curve role aliases are authenticated, historical fixings remain fixed, and discount and projection clocks are independent.

Rates are continuously compounded built zero-rate nodes, not raw curve quotes. Each optionlet volatility is a named, already supplied flat quote in its own volatility units, not an implied cap premium or an automatically stripped surface. The bounded cap/floor route uses historical-today fixings and excludes as-of paid flows. It does not support CCS, overnight-index products, nonlocal FX crosses, shifted-Black/surface optionlets, exercise, model recalibration, or raw-quote bootstrap. Unsupported source combinations and source-axis, currency, base or domain mismatches fail closed.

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

For a portfolio containing cap/floor trades, pass an explicit `optionlet_vols={trade_id: FlatOptionletVolQuote(...)}` mapping covering exactly those trade IDs to `prepare_batched_exact`. Shared physical volatility quotes are deduplicated and conflicting source definitions rejected. Construct the batch from the resulting complete axis, including the volatility factors. NumPy remains the default; the optional `optionlet_backend=NumericalBackend.torch("cpu")` (from `ingot.numerical.backend`) argument to `run_batched_market_risk` selects the existing shared float64 normal optionlet payoff kernel on CPU Torch. Curve geometry and aggregation remain NumPy; this is forward-only exact pricing, not AAD. There is no implicit Torch dependency or backend fallback.

The workspace limit bounds transient numerical slab arrays; the output-byte limit bounds retained numeric NPV, loss and weight vectors, not all Python receipts, source data, geometry or reducer temporaries. For a different product or raw-quote market, provide an independent exact valuation callback via `run_exact_market_risk`. The caller must bind the portfolio, market dependencies, currency and receipt to each absolute physical mapping, rebuilding affected sources as needed. Do not use a built-in prepared plan through that value-only callback: use its typed bridge so source validation cannot be bypassed.

## When should we change the sampling distribution instead?

[Defensive Gaussian importance sampling](market-risk-importance-sampling.md) is a different solution to the rare-loss problem. It keeps a specified synthetic Gaussian P model and the exact market pricing function, but draws latent scenarios from a frozen defensive mixture with a nonzero nominal component. The exact raw likelihood ratio is target density divided by proposal density. Use the normalized weighted empirical distribution or the separate direct strict-survival and tail-excess estimators. Never treat normalized mass as a raw likelihood ratio for the latter. A deterministic, independent 2d+1-price gradient pilot is charged to the valuation budget; this is not AAD or a hard loss bound.

In the actual six-trade synthetic experiment, a 4,097-price budget (including base and the full 43-price pilot for the tilted method), with 100 repeats and a separate two-million-price nominal reference, gave direct 99.9% VaR/ES relative RMSE 0.37%/0.56%, versus 4.44%/5.12% for nominal sampling. See the [recorded receipt](benchmark-results/gaussian-importance-sampling.json) and [mathematics](market-risk-importance-sampling.md) for source and proposal details, direct-vs-normalized estimates and reference uncertainty. These are errors against a finite sample of an assumed P distribution, not a calibrated production P model, certified risk bounds or a wall-clock speedup claim.

For exposure risk, the separate [proxy-stratified PFE estimator](proxy-stratified-pfe.md) instead partitions a frozen **equal-mass nominal path population** and revalues a random sample in every stratum. It consumes exact net/closeout marks with design weights, not market-risk losses or proposal likelihoods. Its weighted-left PFE convention does not change ordinary full Monte Carlo ORE nearest-rank PFE. Do not combine the two weighting designs implicitly.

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

At the original notebook-17 checkpoint (9 December 2026), an Apple Silicon execution using Python 3.14.6, QuantLib 1.44 and NumPy 2.5.5 ran all 13 executable cells in a fresh Jupyter in-process kernel. Notebook outputs are retained as measured illustrations, not timing requirements.

| Teaching workload | Observed result |
| --- | --- |
| Six trades, three currencies, 17 factors, 36 resolved cashflow rows; 64 identical weighted scenarios | Ordinary independently rebuilt scalar pricing 63.943 s; cold typed batched pricing 0.0077 s, prepared reuse 0.0014 s. Maximum scenario NPV difference USD 1.11 × 10⁻⁹. The ordinary route includes isolated QuantLib coupon-worker process launches and repeated dated-curve/contract preparation; this is workflow overhead, **not** a pure numerical-speed or native ORE comparison. |
| Same prepared geometry, 10,000 identical scenarios | Prepared one-row loop 1.0163 s vs typed slabs 0.0595 s (17.1× in this run); all scenario PVs/losses and 99%/99.9% empirical tails reconciled. Both use the same prepared financial model. |
| 10,000 nonlinear synthetic losses with an analytic remainder bound | 99%: 109 exact rows; 99.9%: 12. Both VaR and ES equal the full exact reference. This tests the selection algorithm, not the availability of such bounds on real products. |
| Same nonlinear toy with an estimated ±1 envelope | 64-price budget: 43 observed contradictions and zero indicative VaR/ES width, still **uncertified**. Full fallback: 10,000 actual losses and 5,838 contradictions; exact reference. |

The toy uses $p=130x+40y$ and $L=p+4\sin(xy)$, so $[p-4,p+4]$ is a genuine bound by construction. The notebook is executable in a fresh standard Jupyter kernel; see the [notebook execution command](../notebooks/README.md#run-in-fresh-kernels).

### Exact normal optionlet slab baseline

The same four-trade synthetic USD reporting book (local IRS, deliverable FX forward, long cap and short floor, 16 optionlets, 11 physical factors) used in the historical surrogate experiment below was repriced on the **identical** 2,000 and 10,000 held-back shock batches. Both batch digests match the earlier experiment, including the added stress. The independent QuantLib comparator builds raw instruments and relinks the dated discount/projection curves and normal volatility quote per scenario. All 48,000 held-back trade valuations and the base were compared.

| Scenarios | Existing scalar resolved INGOT, both tails | Relinked QuantLib pricing only | Exact typed NumPy, both tails | Exact typed CPU Torch, both tails |
| ---: | ---: | ---: | ---: | ---: |
| 2,000 | 1.273 s | 0.0756 s | 0.01665 s | 0.01921 s |
| 10,000 | 6.209 s | 0.3706 s | 0.07814 s | 0.08228 s |

Measured on the same Apple Silicon machine using QuantLib 1.44, NumPy 2.1.1 and optional CPU Torch 2.7.1 (one thread), 9 December 2026. At 10,000 scenarios the separate raw NumPy run retaining each trade PV took 0.04216 s. The typed totals include source binding, scenario transforms, exact pricing receipts and both weighted VaR/ES reductions. The independent QuantLib column is **pricing only**, not a matched full risk wall-time claim. The exact INGOT plan took 0.0036 s to compile; one-off Torch initialization was 0.599 s, not included above.

Maximum difference from independent QuantLib across all trade marks was USD 1.22 × 10⁻⁸, across portfolio NPVs USD 1.88 × 10⁻⁸, and across 99%/99.9% VaR and ES below USD 5 × 10⁻⁹. Historical known optionlets, negative rates, signed/negative-gearing contracts, named curve aliases, deep tails and foreign reporting conversion also have focused native checks.

**Decision: use exact batching for this scope.** The new exact 10k mixed-book cost of 0.078 s is roughly 80× faster than the old scalar resolved comparator and about 15× faster than the historical 1.157 s fit plus two confidence-level selective-repricing workload. Torch did not improve this small optionlet book. Do not use a statistical surrogate to replace these cheap exact prices.

Reproduce the matched-source benchmark with the optional CPU Torch and test extras installed:

```sh
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/benchmark_batched_optionlets.py --sizes 2000 10000 \
    --output /tmp/ingot-batched-optionlets.json
```

[Measured receipt](benchmark-results/batched-normal-optionlets.json), source implementation checkpoint `c7a0665ec0bde53888e8486deb9ab94c2acefe71`. This is not a native ORE CLI benchmark or full volatility-surface repricing claim.

### Research: AAD-informed nonlinear loss proxy

A separate optional **research prototype** (`ingot.market_risk.surrogate`) uses existing deterministic resolved NumPy product pricing and the actual Torch float64 NPV gradient. The loss anchor is `base PV - scenario PV`, so the first-order loss approximation is **minus** the NPV gradient dotted with physical shifts. A quadratic correction can be fitted in a reduced PCA subspace; its value and gradient at the base remain zero. This is fitted curvature, not an AAD Hessian or a new financial pricing model.

`ResolvedSurrogateBook` binds compatible resolved IRS, direct deliverable FX and normal-volatility cap/floor plans to one reporting market. `fit_gradient_loss_surrogate` receives disjoint equally weighted positive-mass training and calibration batches; `predict` rejects physical/ID overlap with those folds. The held-out candidate and its residual radius are statistical, not hard bounds. Rows outside the observed training envelope must be repriced exactly before selective ranking. The finite coordinate/radius envelope is a conservative extrapolation guard, not a proof of the full statistical support; being inside it is not a safety guarantee. `refine_surrogate_tail` uses statistical assurance, with full exact fallback by default or an explicitly limited budget; certification is possible only with the full exact weighted reference. Raw-quote calibration, shifted-Black/surface domains, other nonlinear instruments and XVA/model-path risk are not covered by this prototype.

The earlier versioned research benchmark uses 512 training, 256 calibration and separate 2,000/10,000 held-out rows, with one added stress outside the observed training envelope in each holdout. It compares exact source values with rank-0 AAD delta and fitted quadratic corrections, freezing the candidates before the holdout. Recorded CPU Torch 2.7.1/NumPy 2.1.1, one Torch thread, 10,000-row historical examples:

| Exact baseline and book | Rank-0 selective estimate | Interpretation |
| --- | --- | --- |
| Two linear trades, optimized exact typed slabs: 0.052 s | 690 exact rows, 0.200 s per tail run | Slabs win. Do not pay proxy overhead for already-cheap exact pricing. |
| Four trades (IRS, FX forward, long normal cap, short normal floor), 11 factors; **historical scalar baseline** 5.990 s | 698 exact rows (198 mandatory outside-envelope rows + 500 selective), 0.482 s at 99%, 0.514 s at 99.9% | Fit/calibration 0.161 s, Torch initialization 0.551 s. The later exact slab baseline is 0.078 s for both tails on the identical scenario batch, so this proxy is not recommended for flat normal optionlets. |

In that particular frozen mixed cap/floor holdout, unrefined rank-0 proxy error was 2.06% VaR / 2.18% ES at 99%, and 3.32% / 6.23% at 99.9%. Selective point estimates subsequently matched both exact empirical risk values; every reference tail row was among the exact-priced rows, as checked **retrospectively**. Nevertheless the result was `statistical_estimate_only` at both levels. Fitted rank-6/11 corrections lowered some RMSEs but did **not** consistently improve the tail errors. No model was selected using the held-out results, and this example does not establish prospective accuracy or ORE parity. The later exact slab comparison above establishes that even this successful historical statistical selection is slower than optimized exact pricing on the same mixed book.

To reproduce the research comparison from this checkout (optional CPU Torch):

```sh
python -m pip install -e '.[aad,test]'
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/benchmark_market_risk_surrogate.py \
    --sizes 2000 10000 --output /tmp/ingot-market-risk-surrogate.json
python -m pytest -q tests/unit/market_risk
```

The [historical measured receipt](benchmark-results/aad-surrogate-historical.json) and regenerated JSON record source and fit identity, exact baseline, separate fit/prediction/refinement timings, error, outside-training-envelope counts, exact-price counts, tail recall and certification. It uses the committed synthetic fixture, not private data, stored prices or native ORE output.

### Where statistical selection still earns investigation

For numerically costly instruments, the comparison changes. These are separate research harnesses using actual native instruments and independently checked cached exact comparators, not extensions to the supported exact slab product coverage.

| Actual source and heldback sample | Cached exact reference | Fit plus selective estimate | Interpretation |
| --- | ---: | ---: | --- |
| EUR callable bond, 96-step Hull–White lattice, 10k | 9.058 s, both tails | 0.980 s, both tails | 9.2× including fit; 721 unique exact scenarios. |
| GBP convertible, 128-step European CRR lattice, 10k | 0.495 s, both tails | 0.170 s, both tails | 2.9× including fit; 1,195 exact scenarios. |
| Three varied GBP convertibles, 256 steps, 10k | 3.242 s, both tails | 0.684 s, both tails | 4.7× including fit; 1,537 exact scenarios. |
| Three varied EUR callable/puttable bonds, four dated rate nodes, 256 steps, 2k | 70.789 s, both tails | 17.896 s, both tails | 4.0× including fit; 248 exact scenarios. Direct cached QL all rows, independent fresh public-source controls and 128 sampled holdback rows. |
| Three EUR physical Bermudan swaptions, explicit GSR sigma shocks/64 integration points, 10k | 203.658 s, all scenarios | 10.625 s fit + 13.58–13.63 s per confidence | Around 8.4× including fit **per confidence**, 655 exact rows per run. Anchored FD quadratic; not AAD. |
| Same three Bermudans, fresh independent same-distribution 10k | 199.437 s, both tails | 10.473 s fit + 7.66 s warm, both tails | 26.0× warm, 11.0× cold; 400 unique exact rows and exact sample VaR/ES, but statistical only. |

The callable/convertible [cached exact benchmark and receipts](market-risk-cached-bond-benchmarks.md) compare explicit contract/market assumptions, relinked models or observable quotes, and actual full lattice valuations. The fitted model is derivative-free. All cached/public marks in the first three books agreed within 3.26 × 10⁻⁹ local currency units. These tests include multiple trades, adverse shocks, near-par/conversion controls and finite-grid sensitivity; doubling grid resolution can change PV materially. The 10k three-convertible residual coverage was only 97.68% despite nominal 99%, and the three-callable pure-proxy stress loss was EUR 65,639 versus the actual EUR 23,605. Mandatory exact stress prices and truthful uncertainty labels matter.

The [Bermudan GSR study and receipts](market-risk-bermudan-proxy.md) use separate dated discount/projection curve coordinates and explicit positive sigma shocks, not raw swaption volatility quote recalibration. Quadratic and cubic candidates recovered both held-back tails in the chosen synthetic tests, but the FD delta-only candidate failed even with full true-tail recall at 99.9%: remaining erroneous proxy losses can contaminate global ranks. The chosen GSR model family, explicit sigma scenario assumptions and finite numerical resolution are part of the comparator.

The subsequent **predeclared fresh validation** is more instructive than choosing the lowest budget on the original holdout. On a fresh 10,000-row draw from the original distribution, a 175-row cubic policy missed its 99.9% VaR target by 5.12%; a dual-tail policy using 311 unique exact rows missed the 99% VaR target by 0.186%. Both fail the preset 0.1% criterion. The simple shared 400-row (4%) cubic policy recovered all 101/11 true tail IDs and both empirical VaR/ES pairs, but 46 observed interval contradictions preclude certification. On a second, synthetically shifted 2,000-row distribution, required exact envelope/stress exceptions grew to 506 (25.3%). They exhausted all three scaled budgets, leaving no discretionary tail selections. Each policy failed, with 8.80% and 9.56% VaR errors at 99% and 99.9%. All explicit stress cases were priced; this alone did not ensure accurate ranks.

Do not deploy a universal fixed repricing percentage or drop mandatory exceptions to meet a budget. A future policy should reserve discretionary tail capacity separately from mandatory exceptions, and abstain or use a complete exact fallback when extrapolation exhausts the budget or regime drift is suspected. No such revised policy has been validated yet. Train and calibrate it without reusing either fresh holdout, then test another independent draw. [Fresh validation receipt](benchmark-results/bermudan-fresh-validation.json); [original retrospective budget sweep](benchmark-results/bermudan-budget-sweep.json.gz).

All successful partial results are **statistical estimates only**, not certified bounds or proof of future tail accuracy. A funded complete fallback prices every positive-weight row, returns the exact empirical reference, and eliminates the avoided-valuation speed advantage. Measured full fallbacks and scope limits are in the linked reports.

**Engineering decision:** make full exact valuation cheaper first. Selective pricing is worth investigating only where the best available exact comparator is genuinely costly, with fresh held-out accuracy, total cost including calibration, source identity and explicit fallback. The existing ORE XML MarketRisk sensitivity and stress coverage is a different acceptance track, described in [current status](current-status.md). This P risk module and research evidence make no new ORE compatibility or production certification claim.
