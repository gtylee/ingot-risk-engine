# PFE option-like control variates and importance sampling (historical research)

This note preserves a separate two-asset option research program, including
cross-fit and state-conditioned controls. The current typed LGM request and
its public results live in [Part II of combined notebook 18](../notebooks/18_budgeted_pfe_sampling.ipynb). The experiments in this note are not that notebook’s LGM API results; see the scripts named below to reproduce this historical study.

The original research study is a matched-budget experiment on a nonlinear two-asset option portfolio. It computes uncollateralised exposure and a simplified
fully settled frozen-VM gap with the INGOT Black kernel. It is a one-date
research experiment, not a new XVA engine, a production CSA or ORE parity gate.

## Design and reproducibility

Run the notebook from the repository root with INGOT, NumPy, QuantLib, pandas,
and matplotlib installed. The support script
`scripts/research_pfe_variance_reduction.py` uses standard-library normal
probabilities; it has no additional numerical dependency. The actual notebook
receipt uses a fresh IPython process with explicit display and stream capture.

- Risk-neutral four-dimensional independent normal coordinates and fixed
  frozen-delta direction; no extra controls inferred from the reference.
- Exact undiscounted means for calls on the standard-normal score
  (strikes 1, 2, 2.5), and digital payoffs at the 95%, 98%, 99% normal quantiles.
  They are controls for the **survival indicator**, not means used as PFE.
- Per-threshold OLS coefficients frozen on independent exact pilot;
  at least 48 or 25% of the total requested paths. Ridge, clipping,
  monotonic upper envelope and threshold interpolation are explicit.
- Importance: defensive half-nominal, half-Gaussian-shifted proposal
  with fixed shift 2.5 along delta direction, exact likelihood ratios
  on all paths and bounded weights at 2. No self-normalization.
- Combination enters weighted controls centered on the exact target
  mean. The pointwise survival estimator is conditionally unbiased
  before clipping/monotone repair; inversion is not.
- 64 independent replicate seeds, each 128, 512 or 2,048 total exact
  trajectory valuations. Closeout values both dates for every method.
- Independent one-million-path reference, two separate 500k draws
  (31.3022/31.4044 USD ordinary, 5.6793/5.6763 USD gap).
  Combined references 31.3493 and 5.6782 USD.
  This research-only reference and plots are excluded from every candidate.
- One shared 4,096-price pilot/64 independent estimates, each with
  448 exact path valuations, costs exactly 512 prices per run on batch
  accounting; only for an unchanged model/book.

## Results: 99% PFE relative RMSE (%)

| Exact paths | Exposure | MC | Option CV | Digital CV | IS | IS + CV |
|---:|---|---:|---:|---:|---:|---:|
|128|ordinary|11.663|19.439|20.338|3.652|5.249|
|512|ordinary|6.086|6.800|5.839|1.988|1.772|
|2048|ordinary|3.411|3.492|2.902|0.920|1.023|
|128|frozen VM gap|18.796|30.935|29.922|8.542|12.322|
|512|frozen VM gap|8.828|13.350|10.126|4.577|4.913|
|2048|frozen VM gap|3.615|6.613|5.369|2.343|2.947|

At 512 paths ordinary exposure MC / IS / IS+CV mean runtime was
1.273 / 1.320 / 2.393 ms, and frozen-VM gap 2.506 / 2.508 / 3.864 ms.
Measured on the actual vectorized Black test; not a complete XVA timing,
and no claim about expensive exercise products. The notebook contains bias,
empirical 5th–95th error range, pilot/main counts and ESS as diagnostics.

With the shared pilot, ordinary option CV / IS+CV RMSE were 4.601% /
1.800%, gap 8.857% / 4.432%; amortized total times were respectively
1.400 / 1.455 ms and 2.619 / 2.654 ms. Conditioning on a single shared fit
only measures that fit, not performance averaged over new pilot fits.

## Interpretation

The inexpensive importance proposal materially improved ordinary and gap
tail estimation on the same exact path budget. Option-control noise and
lost pilot budget can overwhelm the benefit, especially when the true
tail depends on gap/nonlinear dynamics not captured by the frozen direction.
Do not assume that high value correlation implies high exceedance
indicator correlation. Rare pilot events, fit reuse assumptions, finite
reference uncertainty, monotone inversion bias and missed exposure modes
all limit generalization. This is independent random sampling, not the
finite-population equal-mass stratification in Part I of notebook 18 or physical VaR.
A QMC comparison is not included.

The seven executable invariant tests verify known option expectation and
target-law weighting/centering, order-statistic/tail calculation, and actual
price-count instrumentation for each candidate. These tests do not assert a
specific variance-reduction improvement on every seeded draw.

## Part II: diagnose and fix control design

The same notebook now includes an independent evaluation wave (new 64 seeds).
The support script `scripts/research_pfe_crossfit.py` contrasts one fixed tail
option/digital/ramp, the original three-option controls, and state-aware
gap controls. These are research estimators, not new production interfaces.

An independent 100k-path oracle fit per proposal/control is diagnostic only:
at the reference 99% threshold the within-oracle-sample multiple-regression
indicator R² was 60.9% ordinary and 28.6% gap for the original three calls.
For the single 99%-strike call the numbers were 47.5% / 17.9%.
A single soft digital (call spread) was 61.6% / 25.1%. Under IS the
original gap-control R² dropped to 6.7%; the residual tail indicator is
different from the nominal indicator.

To align the gap predictor, compute actual Black deltas times spot and
the normal gap factor loadings, then project the independent gap Brownian
shock into dollars. Conditional on the previous state, this proxy is
exactly normal with scale computed from the loading norm. Conditional
digital/call-spread expectations are analytic; centering a control by its
own state-dependent conditional expectation is exact under Q.
The global and split variants instead integrate smooth conditional
expectations over the earlier two normal coordinates with Gauss-Hermite:
48- vs 64-point per-dimension mean differences <8e-10 for digitals and
<4e-10 for ramps. This numerical control mean, not a full pricing
approximation, introduces a tiny possible centering error. On an independent
200k weighted draw, each control mean was within 1.33 sample standard errors
of zero. Global/split ramp R² increased to 54.4% nominal and 37.5–37.6%
under IS. Conditional gap ramp R² was 52.7% / 31.8%.

Four-fold cross-fitting allocates every exact path to evaluation once, with
its own exposure excluded from its fitted coefficient. It spends precisely
N full exact trajectories, not N per fold. Coefficients are ridge-stabilized
and estimated independently from each held-out fold. Main results preselect
decreasing isotonic projection of the sampled survival; upper-envelope and
first-crossing alternatives are diagnostics on the same fitted tail.

### New disjoint 64-seed evaluation at 512 exact paths

| Proposal | Control | Ordinary RMSE % | Frozen-VM gap RMSE % |
|---|---|---:|---:|
| MC | none | 7.277 | 7.827 |
| MC | original option set | 8.400 | 13.124 |
| MC | single tail option | 9.141 | 9.174 |
| MC | single tail digital | 4.802 | 7.776 |
| MC | soft digital call spread | 4.855 | 7.789 |
| MC | dynamic conditional digital | — | 7.052 |
| MC | dynamic conditional ramp | — | 7.074 |
| IS | none | 2.166 | 4.741 |
| IS | original option set | 1.641 | 4.530 |
| IS | single tail option | 1.877 | 4.665 |
| IS | single tail digital | 1.902 | 4.761 |
| IS | soft digital call spread | 1.691 | 4.613 |
| IS | dynamic conditional digital | — | 3.328 |
| IS | dynamic conditional ramp | — | 3.298 |
| IS | dynamic global ramp | — | 3.254 |
| IS | dynamic split ramp | — | 3.238 |

The notebook charts additionally show 128/2,048 path trials. These repeated
estimates use independent random paths and common seeds for comparing
methods. They do not represent validation across books or regimes.

The selected isotonic cross-fit mean runtime at 512 paths for ordinary
MC / IS baseline was 1.317 / 1.315 ms, compared with 2.286 ms for MC plus
single digital and 2.947 ms for IS plus original options. For the gap:
MC / IS 2.556 / 2.550 ms, IS plus dynamic conditional ramp 4.022 ms,
IS plus dynamic split ramp 4.541 ms. These times include main path pricing,
control generation, four-fold fitting and isotonic inversion, not diagnostic
alternative inversions. For global/split only, the cached 48x48 quadrature
was constructed before timing; measured separately in a fresh process
at 2.25 ms for the ramp, including 2,304 cheap delta evaluations and no
new exact marks. Add that on first use (and invalidate on model/book change).
These are not complete XVA runtimes.

### Independent-oracle ablation at 512 paths, original option set, MC

| Isotonic estimator | Ordinary RMSE % | Frozen-VM gap RMSE % |
|---|---:|---:|
| No control, grid inversion | 7.277 | 7.822 |
| Oracle beta, full budget | 3.800 | 7.053 |
| Oracle beta, discard first 128 paths | 3.889 | 8.071 |
| Fit on first 128 paths, discard them | 8.419 | 12.190 |
| Fit cross-fold, use all 512 | 8.400 | 13.124 |

Thus the main issue was not merely wasting pilot paths: using the original
three payoff controls, estimation of coefficients on the sparse rare-event
indicator destroyed much of the attainable gain. Upper-envelope inversion
also biased the estimated PFE upward (e.g. cross-fit ordinary +3.02% bias vs
+1.58% isotonic and +0.73% first-crossing). No inversion won consistently;
the choice must be predeclared, not selected by the reference.

At this scale the sensible candidate is a simple tail-aligned control for
ordinary exposure and dynamic state-aware control for gap exposure,
especially when combined with importance sampling. Compare against
cheap exact pricing, account for all runtime and maintain independent
evaluation when changing the control design.

Four additional tests verify the quadrature convergence and conditional
weighted centering, actual held-out fold isolation, one exact call over all
paths, and monotonic inversion behavior. Total 11 focused tests passed.

## Part III: does a state-dependent coefficient improve the tail control?

Inspired by the dynamical conditional-control idea, we tested a simple
state-dependent coefficient without increasing the exact pricing budget.
This is an empirical adaptation to PFE exceedance, not a replication of a
paper's kernel estimation or Gaussian-process algorithm. The concise
notebook retains the global-coefficient call-spread thesis because the
additional dynamic coefficient did not robustly improve it.

For a threshold (k), replace the scalar (eta(k)) with
(eta(k,s)=b_0(k)+b_1(k)s). Regress on the two controls (c) and (sc).
The state is a clipped orthogonal Brownian coordinate for ordinary exposure
(independent of the control score and importance tilt), or clipped
log-dollar-delta scale relative to the anchor divided by 0.25 for the gap.
The latter is known at initial observation before drawing the independent
gap shocks. The gap control is the importance-weighted difference of its
call-spread payoff and analytic conditional mean. Consequently both
interacted features remain target-mean-zero. This would not hold for an
arbitrary state chosen from the same shock as the control without further
conditional-centering derivation.

Fit the two coefficients on three folds and evaluate on the held-out fold,
so every exact path is included and no path fits its own coefficient.
Use a fixed ridge penalty of 0.5 times the slope feature variance, compared
with 0.0001 times intercept variance, shrinking towards the existing scalar
control. No reference-based tuning. The initial exploratory 24-seed probe
used distinct seeds; the validation below uses 64 new paired 88100–88163
seeds at each path count. The same independent million-path reference is
computed solely to measure error. Both methods evaluate exactly (N)
trajectories (two exact valuation dates each in the frozen-gap case).

| Exposure | Proposal | Paths | Global RMSE % | Conditional RMSE % | Global bias % | Conditional bias % | Global ms | Conditional ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ordinary | MC | 128 | 12.445 | 12.755 | 1.920 | 1.005 | 1.706 | 2.023 |
| ordinary | MC | 512 | 4.461 | 5.029 | 0.149 | -0.056 | 2.352 | 2.887 |
| ordinary | MC | 2048 | 1.816 | 1.746 | -0.101 | -0.119 | 5.376 | 5.909 |
| ordinary | IS | 128 | 3.898 | 3.778 | 0.391 | 0.201 | 1.746 | 2.108 |
| ordinary | IS | 512 | 1.744 | 1.750 | 0.031 | -0.046 | 2.477 | 2.970 |
| ordinary | IS | 2048 | 1.004 | 0.951 | 0.095 | 0.125 | 5.561 | 6.100 |
| gap | MC | 128 | 25.095 | 25.384 | 4.209 | 4.462 | 2.553 | 3.063 |
| gap | MC | 512 | 6.886 | 6.995 | 1.446 | 0.931 | 4.082 | 4.944 |
| gap | MC | 2048 | 3.160 | 3.096 | 0.487 | 0.440 | 10.151 | 11.789 |
| gap | IS | 128 | 8.256 | 8.346 | 1.183 | 1.348 | 2.408 | 2.954 |
| gap | IS | 512 | 3.541 | 3.563 | -0.048 | -0.061 | 4.035 | 4.859 |
| gap | IS | 2048 | 2.086 | 2.080 | -0.051 | -0.049 | 10.140 | 11.640 |

At 512 paths with importance sampling, ordinary RMSE rose slightly
(1.744% to 1.750%); gap RMSE rose slightly (3.541% to 3.563%).
At 2,048 paths the ordinary benefit was small (1.004% to 0.951%);
the gap benefit was negligible (2.086% to 2.080%). Nominal simulation
at 512 paths became worse for both cases. The added local calculation
typically costs 15–20% more at this scale, including the extra feature
work and regressions. The new raw-results receipt includes paired
squared-error differences and their standard errors; the direction of
improvement is not stable across budgets and cases. Do not promote a
local coefficient based on its best observed cell.

This result is specific to the fixed simple linear state basis and
shrinkage rule, not a statement that conditional coefficients cannot help.
The dynamic gap control already conditions on state for its dollar scale
and payoff mean. Further local fitting spends scarce tail information on
another coefficient and yields little additional gain in this test.
More complex local regression/GPR would require an independent business
case, validation across portfolios and a cost comparison; the scalar
coefficient is the better default on this measured evidence.

Reproduce the full matched comparison:
`PYTHONPATH=src python -m scripts.research_pfe_conditional_beta`.
See [recorded JSON](benchmark-results/pfe-conditional-beta.json).
Five additional invariant tests validate weighted conditional centering
for nominal/importance proposals, held-out fold isolation and actual exact
path count. Sixteen focused PFE research tests pass in total.
