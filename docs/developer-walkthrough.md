# INGOT developer walkthrough

This guide follows one request from raw files through deterministic valuation,
then describes scenario, exposure and closeout contracts. The formula examples below explain individual kernels; [current status](current-status.md) records the broader source configurations actually implemented. It focuses on the
contracts that are easy to break: date clocks, rate conventions, payer signs,
path order, and the point at which discounting occurs.

## 1. Find the layer you need

| Change | Start here | Keep the boundary |
| --- | --- | --- |
| Add or reject a pricing XML feature | `src/ingot/adapters/ore_input.py` | Convert supported input into domain values; do not price in the adapter. |
| Parse ORE simulation definitions | `src/ingot/ore_definitions/` | Preserve XML fields as immutable definitions and report capability blockers; do not imply parsed XML is executable. |
| Add an immutable request/result field | `src/ingot/domain/` | Validate units, dates and mutually exclusive contract fields. |
| Add a market mapping or supported curve recipe | `src/ingot/adapters/ore_market_snapshot.py`, `src/ingot/market/` | Resolve source roles and quote provenance in the adapter; keep typed curve construction in the market layer. |
| Change deterministic signed amounts | `src/ingot/pricing.py` | Operate on evaluated flows and explicit context only. |
| Change cap/floor stripping or valuation | `src/ingot/capfloor/` | Keep term quotes distinct from optionlet vols and keep index/coupon accrual separate. |
| Change report shape or CSV fields | `src/ingot/reports/ore_csv.py` | Update its explicit schema and external comparator tolerance declarations together. |
| Adapt a pinned ORE example into report inputs | `src/ingot/adapters/report_inputs/` | Keep raw XML, portfolio selectors, provenance checks and source-only field population here; keep schemas and serializers reusable under `src/ingot/reports/`. |
| Change shared resolved tensor arithmetic or adjoints | `src/ingot/numerical/`, explicit `aad*.py` APIs | Resolve convention geometry before the graph, share NumPy/Torch formulas and keep derivation scope explicit. |
| Compile a large net-only linear portfolio | `src/ingot/portfolio_compression/` | Aggregate only economically identical contractual shapes within legal nets; preserve original identity for optional drilldown. |
| Change scenario math | `src/ingot/simulation/` | Preserve model-time units, labelled measure, seed and path axis. |
| Change pathwise swap lifecycle | `src/ingot/scenario_pricing/` | Include event dates, retain fixed coupons after fixing, remove paid coupons from remaining value. |
| Change netting or CVA/DVA kernels | `src/ingot/exposure/kernels.py` | Keep raw and deflated types separate; net before applying positive/negative parts. |
| Change CSA margin or closeout | `src/ingot/collateral/` | Keep exact event grids, raw currency amounts, ordered path identity and default-date mechanics explicit. |
| Accumulate paid cash through MPOR | `src/ingot/collateral/gap.py` and collateral types | Require an identified payment ledger and explicit `[default,payment,path]` accumulation factors/policy. |
| Deflate collateralized closeout | `src/ingot/exposure/closeout.py` | Divide raw values once by `N(tau)` on exact closeout dates; preserve default mass on `t`; do not feed this type to the ordinary endpoint CVA kernel. |
| Maintain fast external validation | `src/ingot/validation/fast/`, `scripts/compare_pythonore.py`, `scripts/benchmark_pythonore.py` | Keep pinned PythonORE lanes, schemas, provenance and benchmark checks outside pricing/runtime. |

Normal deterministic flow is `read_request -> load_market_snapshot ->
build_source_bound_market -> compile_cashflow_specs -> evaluate_cashflows -> price ->
write_reports`. Raw market selection and validation live in adapters; `engine.run` owns this order. A schedule spec stores contractual
dates and terms; a compiled cashflow additionally stores a selected coupon,
fixing value and payment discount factor.

## 2. Units, signs and deterministic valuation

The domain stores rates as decimal numbers (`0.025` means 2.5%), notionals and
amounts in currency units, accruals as year fractions, discount factors as
dimensionless values, and FX spots as quote currency per unit of base currency
for the pair orientation named in the key.

For a floating coupon with index accrual `a_index`, discount factors from the
forwarding curve give the simple forward:

$$
L(t_0,t_1) = \frac{P_f(0,t_0)/P_f(0,t_1)-1}{a_{index}}.
$$

The contractual spread is added to that index rate. The signed cash amount is
`amount = sign * notional * coupon * a_coupon`, where `sign = -1` for a payer
leg and `+1` for a receiver leg. Its local PV is `amount * P_d(0,pay_date)`.
If local currency differs from the reporting base, the explicit conversion
factor is applied to the local PV exactly once. The elementary formula applies to one leg. Source-selected plain and resettable cross-currency swaps have separate principal, FX reset and currency conversion rules; see [CCS conditional pricing](ccs-lgm-conditional-pricing.md).

The market layer rolls a spot-settlement FX quote back to valuation date using
the configured currency discount factors:

$$
S_{asof}^{A/B} = S_{spot}^{A/B}\frac{P_B(asof,spotDate)}{P_A(asof,spotDate)},
$$

where the stored pair `(A,B)` means units of B per unit of A. An FX forward is
valued as the bought currency's discounted amount translated to base minus the
sold currency's discounted amount translated to base. The traded orientation is explicit. A configured direct/inverse pair takes precedence; only an absent direct source allows an unambiguous selected graph path.

### Cap/floor units and calculation path

Term cap/floor quotes are normal volatilities in rate units per square root of
year. They price helper instruments; they are not copied directly to each
optionlet. The stripper solves for a terminal optionlet volatility that
reproduces each configured helper's term quote, records the quote IDs, and
checks the repriced helper residual. The helper uses the index value date and
excludes the first caplet, following the configured native helper convention.

At valuation, the forward uses index accrual, while the cash amount uses coupon
accrual. With strike `K`, forward `F`, normal volatility `sigma`, and time `T`,
the Bachelier standard deviation is `sigma * sqrt(T)`; the undiscounted call
rate is `(F-K) Phi(d) + sigma sqrt(T) phi(d)` with
`d=(F-K)/(sigma sqrt(T))`. A put uses the corresponding put payoff. Gearing
changes both the effective strike `(strike-spread)/gearing` and payoff sign
when negative. The paid amount is `position * notional * coupon_accrual *
option_rate`; discounting is once at the pay date. The introductory surface rejects unsupported expiry or strike extrapolation. Broader source-specific normal optionlet interpolation/stripping has separate evidence in [cap/floor risk](market-risk-capfloor.md).

## 3. Continuous curves, clocks and path identity

`ContinuousCurveView` exposes `discount(t)` and `instantaneous_forward(t)` to
LGM, plus `discount_date(date)` to valuation. A view carries its reference
date, canonical day-counter label, interpolation label, source horizon,
provenance, date-to-time function, and original interpolation knots as
`(model_time, discount_factor)` pairs. `build_continuous_curve_view` copies the
source QuantLib curve's nodes; adding payment, fixing, or observation dates to
the scenario event grid does not refit or replace those nodes. The fingerprint
includes the knot list. Discount factors are positive and dimensionless, with
`P(0,0)=1`. The finite-difference forward is
`f(0,t) = -d log(P(0,t))/dt`; it supports the implemented deterministic FX
carry path and is not a fixing source.

`SimulationGrid` pairs increasing calendar dates with increasing model times.
The first model time is zero. These are separate coordinates: a caller must
construct the year fractions using an explicit clock. Scenario arrays are:

| Value | Shape | Units |
| --- | --- | --- |
| LGM rate state | `[date, path]` | Integrated Gaussian factor under configured parameterization |
| FX spot | `[date, path]` | Quote currency per unit of base currency |
| Numeraire | `[date, path]` from simulation; `[path, date]` after exposure adapter | Dimensionless, normalized so each path has `N(0)=1` |
| Swap mark | `[date, path]` from path pricer; `[trade, path, date]` in exposure cube | Base currency |

Every output also carries a `ScenarioIdentity`. It includes `run_id`, base and
measure currencies, measure name, reference date, day counter and the ordered
path IDs. Equal path counts do not establish compatibility; the full identity
and order must match. The simulator also fingerprints each model, curve and
grid. Pathwise pricing verifies those fingerprints against its explicit curve
and model before valuation.

## 4. LGM formulas and supported simulation

For piecewise-constant volatility `alpha(t)`, mean reversion `kappa(t)`, shift
`s`, and scale `c`, the implementation computes the exact piecewise integrals

$$
\zeta(t)=\int_0^t \frac{\alpha(u)^2}{c^2}\,du,
$$

$$
H(t)=s+c\int_0^t \exp\left(-\int_0^u \kappa(v)\,dv\right)du.
$$

The Gaussian factor has independent increments with variance
`zeta(t1)-zeta(t0)`. In this parameterization, `kappa` changes the bond loading
`H`; it does not damp the factor transition mean as in an OU state. Given
factor `x_t`, the conditional bond is

$$
P(t,T)=\frac{P(0,T)}{P(0,t)}\exp\left(-(H(T)-H(t))x_t -
\tfrac12(H(T)^2-H(t)^2)\zeta(t)\right).
$$

The implemented numeraire is

$$
N_t=\frac{\exp(H(t)x_t+\tfrac12H(t)^2\zeta(t))}{P(0,t)}.
$$

The initial pathwise numeraire is normalized by its own time-zero value,
so the exposure adapter enforces `N(0)=1` for every path. This formula
illustrates the one-factor LGM kernel. The implemented source-file route
also fits named IR/FX model baskets and generates ordered correlated
multi-currency Gaussian factors under an explicit measure and process clock.
The native in-memory swap route instead accepts caller-supplied parameters.

The deterministic-rate FX quote-measure kernel and the multi-currency
stochastic domestic/cross-asset LGM kernels are distinct. PCG64/MT19937
streams support isolated deterministic replay; the configured native-style
Sobol Brownian bridge is separately tested. Do not assume random-sequence
identity for extra omitted factors. A scoped rate/FX marginal preserves
its ordered source coordinates and records what was omitted.

Factor paths alone are not a market: source-marginal adapters bind them to
selected calibration and simulation curves, and conditional curve views
reconstruct the moving scenario market. See [simulation kernels](simulation-kernels.md),
[scenario market](scenario-market-foundation.md), and [source calibrated paths](exposure-model-path-adapter.md).

## 5. Pathwise swap fixing and payment lifecycle

A floating coupon has a known or projected **index fixing**, an independent
coupon accrual, and a payment date. Before fixing, the projected index is
computed from the selected forwarding curve. In a represented conditional
LGM market this has the same forward shape as deterministic pricing:

$$
L_t=\frac{P_f(t,t_0)/P_f(t,t_1)-1}{a_{index}}.
$$

Use the resolved index/coupon forecast interval (including fixing calendar,
at-par or indexed coupon policy, and any reference-period stub). Add the
contractual spread after obtaining the index rate; discount the signed
cashflow to its actual payment date on its selected discount curve. Never
replace the forwarding role with an economically different discount curve.

On the fixing date, the path-specific index rate is frozen. Every later
valuation reuses that realised rate; past fixing history must be supplied
or loaded from the selected raw source with its explicit today policy.
The ex-payment mark excludes paid coupon and principal amounts. A
contractual-date lifecycle may record their signed amounts separately, so
closeout gap cashflows do not double count remaining value.

There are two deliberately distinct timing policies. The native Python
exact-event lane enriches the observation grid with actual contractual
fixing/payment dates. The ORE source observation lane follows the selected
native monthly/quarterly grid, fixing backfills, moving implied surfaces,
and native exercise observations; its path IDs and calibration are retained.
Selected source IRS, FRA, overnight, optionlet, FX and CCS components now
compose in a common unsecured portfolio. Exercise and CSA have additional
source scope restrictions. Read [heterogeneous exposure](heterogeneous-exposure-marks.md),
[exercise lifecycle](exercise-aware-callable-swaption.md) and the
[original MPOR source contract](ore-mpor-cli.md) before extending those lanes.

The original caller-supplied EUR swap example is preserved as a lower-level
[component diagnostic](scenario-pricing.md); do not mistake its restrictions
for the current engine-wide product list.

## 6. Exposure, netting and CVA/DVA

`TradeMarkCube` stores raw values in `[trade,path,date]`; `NumerairePaths` stores
positive normalized values in `[path,date]`. `deflate_marks` checks grid,
clock, currency, identity, and path order before computing
`V_deflated = V_raw / N` once. Both marks and numeraires otherwise keep explicit
units: marks are currency amounts; numeraires are dimensionless.

For each netting set and path, trades are summed first. With net value
`V[s,p,t]`,

$$
EPE_s(t)=\frac1N\sum_p \max(V[s,p,t],0),\qquad
ENE_s(t)=\frac1N\sum_p \max(-V[s,p,t],0).
$$

PFE uses the non-negative half-up order statistic with index
`floor(q*(n-1)+0.5)` over the complete path population. Path slabs must not
be reduced into separate quantiles and averaged. The kernel does not substitute a closeout horizon or
calculate margin-period exposure.

`CreditInputs` requires non-empty provenance for the caller-supplied survival
schedule and its canonical clock/date grid must match the profile. For supplied
survival probabilities `S_c`/`S_o` and recoveries `R_c`/`R_o`, the implemented
endpoint convention is

$$
CVA=(1-R_c)\sum_{i=1}^{m}EPE_{deflated}(t_i)\times
[S_c(t_{i-1})-S_c(t_i)],
$$

$$
DVA=(1-R_o)\sum_{i=1}^{m}ENE_{deflated}(t_i)\times
[S_o(t_{i-1})-S_o(t_i)].
$$

There is no extra discount factor: exposure was already divided by the
numeraire. This formula and the pure kernels are not a complete collateral,
closeout, credit calibration, wrong-way risk or regulatory XVA stack. Synthetic
cube examples demonstrate the arithmetic only.

## 7. Discrete collateral and closeout

The following explains the separate exact-contractual-date synthetic/lower-level ledger. The ORE `calculationType=Symmetric` stored-cube path instead follows the represented native default/observation conventions, including selected active same- and foreign-currency CSA terms. It does not use the contractual-date policy as a silent substitute. See [active CSA native diagnostics](active-csa-mixed-swap-validation.md) and [MPOR CLI producer/consumer](ore-mpor-cli.md).

The collateral package accepts raw `TradeMarkCube` values, exact schedules and
an expected `ScenarioIdentity`. Its adapter nets only the named netting set and
rejects deflated marks or mismatched dates, currency, clock, trade order or path
order. This path is separate from `deflate_marks` and the direct CVA/DVA kernel.

| Type | Purpose |
| --- | --- |
| `CsaTerms` | Scalar received/posted thresholds, symmetric MTA, calendar-day settlement lag, effective annual remuneration and currency. Thresholds, MTA, lag and remuneration default to zero; currency must be supplied. |
| `MarginEventSchedule` | Exact observation dates and scheduled calls. Calls are on-grid and strictly after the opening date. |
| `CollateralStatePaths` | Settled balance, pending transfer and target in `[date,path]` currency units. Identity is optional for the pure ledger and attached by the adapter. |
| `CloseoutSchedule` | Ordered default dates paired with closeout dates, each on or after default. |
| `PaidCashflowLedger` | Signed source payments in `[payment,path]`, named by payment ID and netting set. |
| `GapCashflowAccumulationFactors` | Explicit positive factors in `[default,payment,path]`, tied to a ledger and policy ID. |
| `GapCashflowPaths` | Raw net gap amounts in `[default_event,path]`, marked `accumulated_to_closeout` and `raw`. |
| `CollateralizedCloseoutPaths` | Raw closeout exposure and frozen collateral in `[default_event,path]`; default and closeout date labels remain distinct. |

For raw netting-set value `V`, the signed target is
`C* = max(V - threshold_received, 0) - max(-V - threshold_posted, 0)`. A call's
residual transfer is target minus settled collateral and all pending transfers.
If its magnitude is at least the symmetric MTA, it becomes pending until the
exact `call_date + settlement_lag_days` grid date. Due transfers settle before
that date's call. Settled collateral grows by `(1+r) ** (days/365)` using the
effective annual remuneration rate.

Each default date is evaluated as its own hypothetical scenario. Earlier
scheduled calls survive into later-default scenarios. On the current default
date, due settlements happen first, the new call is suppressed, pending
transfers are cancelled, and later calls stop. The settled balance is frozen
at default and remunerated to closeout. The raw result is
`V(closeout) + gap_cashflows - frozen_collateral`; gap amounts must already be
accumulated through `(default, closeout]` and are added once. No interpolation,
gap discounting, numeraire deflation, or CVA integration occurs in the
collateral call.

`accumulate_gap_cashflows` consumes `PaidCashflowLedger` amounts in
`[payment,path]` order and explicit positive factors in `[default,payment,path]`
order. The required policy ID records the caller's accumulation rule. For each
default/closeout pair it applies factors only to payments in
`(default,closeout]`, sums the signed amounts, and returns raw `GapCashflowPaths`
with source-ledger, source-payment, and included-payment IDs. It does not infer
a rate or numeraire ratio.

For a separate deflation step, `exposure.closeout.deflate_closeout_paths`
consumes raw `CollateralizedCloseoutPaths`, exact-grid `NumerairePaths`, and
`DefaultProbabilityIncrements` keyed by default date `t`. It returns
`DeflatedCloseoutPaths` with values `E_raw(t,tau,p) / N_p(tau)`; each division
uses the closeout-date numeraire exactly once, while the default probability
remains indexed at `t`. It does not convert the result to
`DeflatedExposureProfiles`, so `compute_cva_dva` cannot consume it. The separate
`integrate_closeout_credit` consumes `DeflatedCloseoutPaths`, taking positive and
negative parts pathwise and weighting by the independent default increments at
`t`, with recoveries and no extra discount.

`CsaTerms` describes terms for a CSA already selected by the caller. This lower-level introductory ledger does not itself define all source switches or collateral/account controls. The scoped source Symmetric adapter additionally represents directional MTA and eligible foreign cash collateral. Unsupported initial margin and other controls remain guarded. The optional `initial_vm` argument defaults to zero. See
[`collateral-mechanics.md`](collateral-mechanics.md) for the full event-order,
gap-cashflow and closeout-deflation contract and input limitations.

## 8. Optional adjoints and net-only execution

The standard flow above uses ordinary pricing, calibrated source paths and
the native exposure/report precision conventions. Two explicitly selected
execution contracts reuse its numerical semantics:

- [Optional AAD](aad-architecture.md) resolves immutable contractual
  coefficients and curve geometry before evaluating a float64 NumPy or
  Torch graph. Frozen-model NPV/CVA/DVA adjoints net every live trade on the
  same legal net before taking positive/negative parts. Gradients across
  discrete collateral/exercise switches and PFE rank changes are excluded.
  The model-risk and calibration-quote APIs have their own stated dependency
  and conditioning assumptions.
- [Net-only compression](super-swap-compression.md) aggregates exact linear
  contractual contributions sharing the same priced shape inside one legal
  net, and values the resulting terms on the same native LGM/FX state. It
  retains an auditable original portfolio and event/path identities. The
  reordered sum is an economic float64 alternative; it is not a promise of
  matching every uncompressed trade's native report rounding.

Neither mode silently changes ordinary `AnalyticsRequest` behavior. For
large source-file calculations use [lean output](cli-compatibility.md#lean-ccs-containing-swap-reports)
when large cube transport is unnecessary; this is independent of compression.

## 9. Evidence, tests and extension steps

Use the evidence label that matches the run:

- **Observed native fixture evidence:** dated raw-only ORE/INGOT runs and their
  exact versions/tolerances in `docs/acceptance.md` and
  `docs/validation-infrastructure.md`.
- **Observed PythonORE comparisons:** separate pair outcomes in the validation
  record. PythonORE unsupported inputs or diagnostics do not alter native
  acceptance.
- **Local implementation tests:** unit/integration tests for a typed contract
  or mathematical identity. These establish only the cases they execute.
- **Synthetic examples:** constructed path arrays used to verify exposure,
  netting, or XVA arithmetic; they are not external pricing comparisons.
- **Historical evidence:** recorded runs from their stated baseline and
  environment. Do not describe them as freshly rerun against another commit.

Before extending a feature:

1. Find the narrowest owning layer from the file map and make unsupported cases
   explicit before adding a fallback.
2. Record units, signs, date conventions, axes, identity and provenance in the
   typed boundary.
3. Add or update deterministic tests for a formula and failure boundaries.
   For external parity, use the raw-only comparison harness and preserve fresh
   process separation.
4. Declare per-field comparator tolerances and keep them fixture-specific when
   residuals are convention/version scoped.
5. Update the architecture/evidence docs with what was actually executed and
   the exact limitation. Do not turn synthetic or historical evidence into a
   broader parity claim.

For the current public API, see [native Python API](native-python-api.md). The component contracts and validation setup are in
[`architecture.md`](architecture.md), [`scenario-pricing.md`](scenario-pricing.md),
[`simulation-kernels.md`](simulation-kernels.md), and
[`exposure-kernels.md`](exposure-kernels.md).
