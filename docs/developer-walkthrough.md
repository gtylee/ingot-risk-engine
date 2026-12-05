# INGOT developer walkthrough

This guide follows one request from raw files through deterministic valuation,
then describes the bounded scenario and exposure path. It focuses on the
contracts that are easy to break: date clocks, rate conventions, payer signs,
path order, and the point at which discounting occurs.

## 1. Find the layer you need

| Change | Start here | Keep the boundary |
| --- | --- | --- |
| Add or reject a pricing XML feature | `src/ingot/adapters/ore_input.py` | Convert supported input into domain values; do not price in the adapter. |
| Parse ORE simulation definitions | `src/ingot/ore_definitions/` | Preserve XML fields as immutable definitions and report capability blockers; do not imply parsed XML is executable. |
| Add an immutable request/result field | `src/ingot/domain.py` | Validate units, dates and mutually exclusive contract fields. |
| Add a market mapping or supported curve recipe | `src/ingot/adapters/ore_market_snapshot.py`, `src/ingot/market/` | Resolve source roles and quote provenance in the adapter; keep typed curve construction in the market layer. |
| Change deterministic signed amounts | `src/ingot/pricing.py` | Operate on evaluated flows and explicit context only. |
| Change cap/floor stripping or valuation | `src/ingot/capfloor/` | Keep term quotes distinct from optionlet vols and keep index/coupon accrual separate. |
| Change report shape or CSV fields | `src/ingot/reports/ore_csv.py` | Update its explicit schema and external comparator tolerance declarations together. |
| Adapt a pinned ORE example into report inputs | `src/ingot/adapters/report_inputs/` | Keep raw XML, portfolio selectors, provenance checks and source-only field population here; keep schemas and serializers reusable under `src/ingot/reports/`. |
| Change scenario math | `src/ingot/simulation/` | Preserve model-time units, labelled measure, seed and path axis. |
| Change pathwise swap lifecycle | `src/ingot/scenario_pricing/` | Include event dates, retain fixed coupons after fixing, remove paid coupons from remaining value. |
| Change netting or CVA/DVA kernels | `src/ingot/exposure/kernels.py` | Keep raw and deflated types separate; net before applying positive/negative parts. |
| Change CSA margin or closeout | `src/ingot/collateral/` | Keep exact event grids, raw currency amounts, ordered path identity and default-date mechanics explicit. |
| Accumulate paid cash through MPOR | `src/ingot/collateral/gap.py`, `types.py` | Require an identified payment ledger and explicit `[default,payment,path]` accumulation factors/policy. |
| Deflate collateralized closeout | `src/ingot/exposure/closeout.py` | Divide raw values once by `N(tau)` on exact closeout dates; preserve default mass on `t`; do not feed this type to the general CVA kernel. |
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

$$L(t_0,t_1) = \frac{P_f(0,t_0)/P_f(0,t_1)-1}{a_{index}}.$$

The contractual spread is added to that index rate. The signed cash amount is
`amount = sign * notional * coupon * a_coupon`, where `sign = -1` for a payer
leg and `+1` for a receiver leg. Its local PV is `amount * P_d(0,pay_date)`.
If local currency differs from the reporting base, the explicit conversion
factor is applied to the local PV exactly once. The current deterministic
swap acceptance slice is single currency; cross-currency swap cashflows are
rejected.

The market layer rolls a spot-settlement FX quote back to valuation date using
the configured currency discount factors:

$$S_{asof}^{A/B} = S_{spot}^{A/B}\frac{P_B(asof,spotDate)}{P_A(asof,spotDate)},$$

where the stored pair `(A,B)` means units of B per unit of A. An FX forward is
valued as the bought currency's discounted amount translated to base minus the
sold currency's discounted amount translated to base. The orientation is
explicit; a missing pair is not inferred from a different market quote.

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
option_rate`; discounting is once at the pay date. The surface deliberately
rejects expiry or strike extrapolation.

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

$$\zeta(t)=\int_0^t \frac{\alpha(u)^2}{c^2}\,du,$$

$$H(t)=s+c\int_0^t \exp\left(-\int_0^u \kappa(v)\,dv\right)du.$$

The Gaussian factor has independent increments with variance
`zeta(t1)-zeta(t0)`. In this parameterization, `kappa` changes the bond loading
`H`; it does not damp the factor transition mean as in an OU state. Given
factor `x_t`, the conditional bond is

$$P(t,T)=\frac{P(0,T)}{P(0,t)}\exp\left(-(H(T)-H(t))x_t -
\tfrac12(H(T)^2-H(t)^2)\zeta(t)\right).$$

The implemented numeraire is

$$N_t=\frac{\exp(H(t)x_t+\tfrac12H(t)^2\zeta(t))}{P(0,t)}.$$

The initial pathwise numeraire is normalized by its own time-zero value, so
the exposure adapter enforces `N(0)=1` for every path. The simulation supports
one stochastic LGM currency. The FX path supports one quote-per-base pair with
deterministic rate curves under quote-currency measure, using log drift
`f_quote - f_base`. Stochastic cross-currency rate/FX dynamics are rejected.
The implementation uses NumPy PCG64 or MT19937 and optional antithetic draws;
it does not claim PythonORE custom RNG or Sobol path parity.

The factor output is not a scenario market. It has no pathwise discount or
forward curve factory and no general calibrated model. Avoid using an LGM
factor as if it were itself a curve or a fixing.

## 5. Pathwise swap fixing and payment lifecycle

`price_swap_paths` accepts one trade's contractual `CashflowSpec`s, actual
`ScenarioPaths`, a curve mapping containing the explicit EUR
`ContinuousCurveView`, matching LGM parameters, and optional historical
fixings. Floating coupons also require the explicit
`CONTRACTUAL_PERIOD_FORWARD` convention. Its curve/model fingerprints must
match the ones bound into the paths. Active future accrual, fixing and payment
dates must be on-grid. Already-started unpaid coupons require raw historical
index fixings before spread. The EURIBOR fixing must be on or before accrual
start, payment must be on accrual end, and payment/index accruals must agree.
Before fixing, the projected coupon uses conditional bonds:

```python
price_swap_paths(specs, paths, {"EUR": curve}, params,
                 observed_fixings=history,
                 rate_projection_convention=CONTRACTUAL_PERIOD_FORWARD)
```

and the index component is

$$L_t=\frac{P(t,t_0)/P(t,t_1)-1}{a_{coupon}}+spread.$$

This first slice requires coupon accrual to equal the contractual period used
for the forward. It does not replace an irregular contractual end with the
standard EURIBOR maturity: the compiled schedule carries `index_maturity_date`,
and output records any date mismatch.

For a raw input run, `price_raw_eur_swap_scenarios` reads a copied
`Input/ore.xml` tree, checks that EUR discounting and EURIBOR-6M share the
explicit configured curve, loads only observed historical fixings, unions
caller observation dates with the contractual event dates, creates a
source-knot-preserving curve view, and delegates to simulation and valuation.
It writes no ORE output. The model parameters are explicit inputs; they are
not calibrated from the file market.

On the fixing date the path-specific index rate is frozen. Every later
valuation date reuses that realized rate; historical fixings must be supplied
explicitly before spread is added. The paid amount is accumulated in a separate
signed ledger on the payment date, while the ex-dividend mark excludes it. This
separates remaining value from realized cash and yields zero mark after all
cashflows mature.

The first slice requires EURIBOR index accrual and coupon accrual to agree
within tolerance. It is not an implementation of arbitrary index conventions,
multiple currencies, collateral discounting, or general scenario revaluation.
The pathwise tests include deterministic zero-volatility reconstruction and
seeded sampling checks; statistical moment checks are not native pathwise
parity.

## 6. Exposure, netting and CVA/DVA

`TradeMarkCube` stores raw values in `[trade,path,date]`; `NumerairePaths` stores
positive normalized values in `[path,date]`. `deflate_marks` checks grid,
clock, currency, identity, and path order before computing
`V_deflated = V_raw / N` once. Both marks and numeraires otherwise keep explicit
units: marks are currency amounts; numeraires are dimensionless.

For each netting set and path, trades are summed first. With net value
`V[s,p,t]`,

$$EPE_s(t)=\frac1N\sum_p \max(V[s,p,t],0),\qquad
ENE_s(t)=\frac1N\sum_p \max(-V[s,p,t],0).$$

PFE uses the non-negative rounded order statistic with index
`floor(q*(n-1)+0.5)`. The kernel does not substitute a closeout horizon or
calculate margin-period exposure.

`CreditInputs` requires non-empty provenance for the caller-supplied survival
schedule and its canonical clock/date grid must match the profile. For supplied
survival probabilities `S_c`/`S_o` and recoveries `R_c`/`R_o`, the implemented
endpoint convention is

$$CVA=(1-R_c)\sum_{i=1}^{m}EPE_{deflated}(t_i)\times
[S_c(t_{i-1})-S_c(t_i)],$$

$$DVA=(1-R_o)\sum_{i=1}^{m}ENE_{deflated}(t_i)\times
[S_o(t_{i-1})-S_o(t_i)].$$

There is no extra discount factor: exposure was already divided by the
numeraire. This formula and the pure kernels are not a complete collateral,
closeout, credit calibration, wrong-way risk or regulatory XVA stack. Synthetic
cube examples demonstrate the arithmetic only.

## 7. Discrete collateral and closeout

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
`DeflatedExposureProfiles` or integrate CVA/DVA, so `compute_cva_dva` still
cannot consume collateralized closeout output.

`CsaTerms` describes terms for a CSA already selected by the caller. The
package has no active/inactive CSA switch, directional MTA, initial margin,
independent amount, haircut, cross-currency collateral or account-closure
policy. The optional `initial_vm` argument defaults to zero. See
[`collateral-mechanics.md`](collateral-mechanics.md) for the full event-order,
gap-cashflow and closeout-deflation contract and input limitations.

## 8. Evidence, tests and extension steps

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

For the complete public API boundary and validation setup see
[`architecture.md`](architecture.md), [`scenario-pricing.md`](scenario-pricing.md),
[`simulation-kernels.md`](simulation-kernels.md), and
[`exposure-kernels.md`](exposure-kernels.md).
