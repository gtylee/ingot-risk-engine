# Optional float64 tensor and AAD architecture

## Choose a risk calculation

These are opt-in APIs, not an automatic extension of ordinary `run`.
Use the [native AAD example](../examples/native_python_aad.py) for a small
multicurrency IRS/FX portfolio's frozen-model NPV, CVA and DVA sensitivities
to physical zero nodes and oriented FX spot quotes. Use the documented
explicit prepared contracts for more extensive results:

| Goal | Verified implementation |
| --- | --- |
| Smooth native NPV deltas | This guide: fixed/term-IBOR swaps, FRA, deliverable FX forwards, normal/shifted Black optionlets. |
| Raw curve quote PV01 | This guide: bounded deposit/swap hybrid Jacobian and implicit adjoint, with rebootstrap validation. |
| NPV, CVA/DVA physical rates and FX sensitivity | [Frozen multicurrency LGM/FX](aad-multicurrency-lgm.md), supported local IRS and deliverable FX forwards with static credit; [simple compounded overnight sparse adjoints](native-overnight-paths.md#optional-sparse-float64-adjoints). |
| Market-quote and model-parameter risk | Later sections here cover bounded curve-quote and ordered LGM/FX model risk; not arbitrary joint recalibration. |
| Collateral/MPOR or physical exercise arithmetic | [Frozen-policy replay](aad-collateral-mpor.md); no policy-switch derivative claim. |
| Source CCS physical risk | [Explicit source-bound CCS graph](aad-ore-frozen-source-ccs.md). |
| Optional CPU Torch XML forward valuation | [Explicit CPU Torch forward](cli-compatibility.md#lean-ccs-containing-swap-reports), not a universal speedup or full XML AAD. |

All real Torch validation uses float64 CPU. The default installation can
run ordinary NumPy calculations without importing Torch. Older milestone
sections below preserve their tested scope and exact receipts rather than
retroactively claiming every later capability.

## First implemented slice

The ordinary `ingot.run(AnalyticsRequest)` path and default NumPy ORE XML
workflow retain their existing semantics. The optional
`ingot.aad` path shares one backend-neutral numerical formula between NumPy
and Torch. It uses the existing native swap schedule, QuantLib contractual
fixed coupon amounts, index conventions and `ql_ibor_coupon_projection_period`
to resolve all dates and historical fixings **before** starting the graph.
The resolved plan contains only immutable numerical data and identities, not
QuantLib objects, live market state or tensors. Each live coupon retains its
adjusted accrual and payment dates, observed fixing or exact projected index
value/maturity dates, coupon accrual and separate index accrual for audit.
Physical curve snapshots preserve the authenticated source knot values and
extrapolation policy. The plan validates each resolved interpolation point
against its dated payment/index period and source-bound base node rates.

Install Torch only when wanted:

```sh
python -m pip install -e '.[aad,test]'
```

```python
from ingot.aad import (
    NumericalBackend, prepare_swap_npv, evaluate_swap_npv, differentiate_swap_npv,
)

# request is an ordinary typed native AnalyticsRequest with pricing selected,
# explicit DatedCurve inputs, and term-fixed/IBOR Swap trades.
plan = prepare_swap_npv(request=request)
pv_by_trade = evaluate_swap_npv(plan=plan, backend=NumericalBackend.numpy())
result = differentiate_swap_npv(plan=plan, device="cpu")

print(result.trade_ids, result.npvs)
for factor, delta in zip(result.gradient.factor_keys, result.delta_per_bp):
    print(factor, delta)  # currency amount per one-bp physical zero-node shift
```

The scope is deterministic, single-reporting-currency native portfolios of
fixed and named term-IBOR swap legs. Separate discount/projection curves,
multiple indices, physical curve aliases, historical/today-fixing policy,
at-par/indexed coupons, irregular and zero-accrual stubs, distinct-calendar
fixed coupon payment adjustments, and negative rates retain the
native contract. Distinct currency requests (e.g. USD and GBP) use the same
compiler; this is not yet cross-currency portfolio AAD.

This is **built zero-node risk**, not market quote PV01 or calibrated-model
risk. Each physical curve/date knot has one ordered factor identity even if
multiple roles or indices consume that curve. A factor is the continuously
compounded decimal zero rate, \(z=-\log P(0,T)/T\), on the selected curve's
own clock. The as-of node is constant and not a risk leaf. Both backends
interpolate log discounts using frozen date geometry, evaluate the same
forward-ratio and signed cashflow formulas, and sum to the same trade order.
The result contains the plan and risk-axis identities and derivative units;
`delta_per_bp` is the local first derivative scaled by 0.0001, not a full
finite-bump P&L. The default graph objective is the sum of portfolio NPVs.
The graph-bearing evaluator can also return per-trade values without
detachment; completed gradient results are materialized only at the explicit
result boundary.

Torch is loaded lazily and is optional. CPU float64 is the validated device;
explicit CUDA is supported only if available, and never falls back to CPU.
MPS is deliberately rejected because it does not provide the required
float64 contract. Existing graph-bearing tensors cannot be silently cast,
moved or reconstructed from nested tensor lists. Distinct risk leaves must
not alias scalar storage, and role aliases share one physical risk leaf. There are no QuantLib
calls in the graph evaluation.

The swap-specific compiler fails closed for overnight coupons, other
products, quote bootstrap inputs, selected advanced analytics, and stochastic
XVA. The separately typed FRA and FX forward compilers below extend the same
deterministic numerical foundation; they do not change the ordinary `run`
API dispatcher or claim support for mixed-product portfolios.

## Validation gates

Compare every base trade NPV against the independently existing native QL
`api.run` route with error at most max(\(10^{-7}\) currency units,
\(10^{-12}|PV|\)). For every selected physical zero node, compare CPU Torch
first derivatives to both central differences of the shared NumPy formula and
ordinary QL repricing at \(h=10^{-5},10^{-6},10^{-7}\) decimal rates. Per-bp
currency error must be at most max(\(10^{-5}\), \(10^{-6}|\text{FD delta}|\)).
The tests exercise two currencies, historical negative fixings, irregular
stubs, both coupon forecast modes, role aliases, canonical axis ordering,
and fail-closed unsupported or disconnected inputs. NumPy/identity/ordinary
oracle comparisons run without Torch; Torch-specific tests are optional.

## Second implemented slice: FRA and deliverable FX forward

The serial curve selector and physical-node validation are shared with the
swap compiler. The same log-discount interpolation, simple-forward formula
and scalar/graph payoff arithmetic serve the existing product kernels and
both numerical backends. These entry points value one typed trade, with
explicit dated curves; they do not read ORE XML or call an ORE executable.

```python
from datetime import date
from ingot.aad import (
    AdvanceFraContract, FxSpotQuote,
    prepare_fra_npv, evaluate_fra_npv, differentiate_fra_npv,
    prepare_fx_forward_npv, evaluate_fx_forward_npv,
    differentiate_fx_forward_npv,
)

# Existing typed context, market and configuration select the physical curves.
fra = AdvanceFraContract(trade_id="fra-1", currency="EUR", index="EUR-EURIBOR-3M", notional=1_000_000,
                         strike=.03, long=True, start=date(2025, 4, 2), end=date(2025, 7, 2))
fra_plan = prepare_fra_npv(contract=fra, context=context, market=market, configuration=configuration)
fra_aad = differentiate_fra_npv(plan=fra_plan)
print(fra_aad.npv, fra_aad.rate_delta_per_bp)

# fx_trade is an existing typed FXForward. Its two discount curves are
# selected by configuration; the value date below is already resolved.
spot = FxSpotQuote(base_currency="EUR", quote_currency="USD", rate=1.125, provenance="asof-source",
    asof=context.asof)
fx_plan = prepare_fx_forward_npv(trade=fx_trade, context=context, market=market, configuration=configuration,
                                 settlement_date=settlement_date, spot=spot)
fx_aad = differentiate_fx_forward_npv(plan=fx_plan)
print(fx_aad.npv, fx_aad.rate_delta_per_bp, fx_aad.spot_delta_per_unit)
```

The FRA supports strictly future fixings on a standard term-index period,
trade-currency NPV and advance settlement at the resolved index value date.
The formula is signed \(N\tau(F-K)/(1+\tau F)\) discounted to asof.
QuantLib resolves the named index's business-day dates, value/maturity
geometry and accrual before the graph. Discount and projection may be
separate curves or aliases of one physical curve. This is not the complete
ORE FRA settlement family: past/today fixings, custom/non-standard periods,
end settlement, overnight indices and third-currency conversion are outside
the verified boundary and rejected.

The deliverable FX forward discounts its bought and sold cash amounts on
their respective explicitly selected physical curves at the supplied
settlement date. It converts the non-reporting amount once, using an asof
spot whose orientation is explicit (quote units per base unit). The raw
quote, date, provenance, value date and contract are part of plan identity.
Reversing the supplied quote preserves PV but changes the risk identity and
chain-rule derivative. Pair-local reporting only; no triangulation, NDFs,
settled/current-day deliveries, or independently shocked third-CCY cross
quotes. The caller must resolve the contractual payment date and provide
consistent spot/discount conventions. The high-level native `run` API's
product support is unchanged.

`rate_delta_per_bp` includes only built continuous decimal zero-rate nodes.
`spot_delta_per_unit` is the derivative for **one raw quote unit**, not one
percent or one bp. `gradient.units` and `gradient.objective.value_currency` identify
factor units and reported currency. This is not quote-bootstrap PV01, FX
percentage delta, or a joint curve/spot reconstruction. Use the NumPy
`evaluate_*` functions without installing Torch.

Independent CPU verification covers three FRA currencies including negative
rates and a shared physical curve, eight FX trade/quote/reporting directions,
and a separately resolved delivery date. Native QuantLib
`ForwardRateAgreement` and `DiscountingFxForwardEngine` supply the base PV
and bumped reference; each rate/spot leaf is checked at three central-bump
sizes. The same slopes are checked against NumPy differences. The observed
maximum native PV error was 0 for these FRA cases and 2.33e-10 currency units
for FX. Maximum native FD error per rate bp was 1.82e-7 currency units;
maximum spot derivative relative error was 8.84e-10 (absolute 0.00110 per
raw quote unit on slopes of approximately a million). These are measured
CPU float64 results, not a claim of broader product or XVA parity.

## Smooth vanilla cap/floor optionlets

The new opt-in compiler uses the existing typed `CapFloorTrade` and
native cap/floor schedule compiler. It resolves term-index fixing and
projection dates using the identical indexed/at-par coupon convention as
the existing pricing path. Historical/today fixings must be supplied for
unpaid optionlets and are constants, not rate or vol leaves. Settled
payments are excluded. This is a deterministic single-trade local-currency
NPV, with explicit dated discount/projection curves.

```python
from ingot.aad import (
    FlatOptionletVolQuote, prepare_capfloor_npv,
    evaluate_capfloor_npv, differentiate_capfloor_npv,
)

# cap_trade is a typed term-index CapFloorTrade.
quote = FlatOptionletVolQuote(
    source_id="explicit-flat-vol", index=cap_trade.index, asof=context.asof,
    volatility=.007, model="normal", day_count="A365F",
)
plan = prepare_capfloor_npv(trade=cap_trade, context=context, market=market, configuration=configuration,
                            quote=quote, at_par=False)
result = differentiate_capfloor_npv(plan=plan)
print(result.npv, result.rate_delta_per_bp, result.volatility_delta_per_unit)
```

The flat source volatility leaf has a named index and source identity,
model, asof and separate expiry clock. Normal volatility is an absolute
decimal rate per square-root year; shifted-lognormal volatility is relative
decimal volatility per square-root year. A Black displacement is explicit
and frozen. `volatility_delta_per_unit` reports derivative per one **absolute
quoted volatility unit**. To obtain a 1-bp absolute volatility derivative,
scale by 0.0001. It is not necessarily the sensitivity of a quoted cap
premium, stripped volatility surface, or shifted model recalibration.
Those require a separately verified bootstrap chain.

Both models reuse the physical curve geometry and forward-ratio kernel.
The Bachelier graph uses the existing stable positive normal-tail math,
including its bounded asymptotic series. The shifted Black graph uses
shared OTM call/put formulas also used by the independent FX target
check. Near zero positive standard deviation, a small-interval
normal-density integral replaces subtraction of nearly equal CDFs;
this retains a positive ATM time value and smooth delta/vega. At ATM
with positive volatility the option is smooth. The graph requires
strictly positive future standard deviation and positive shifted Black
forward/strike. Zero vol, unsupported shift/clock or overnight indices,
missing live historical fixings, all-settled trades, and third-currency
conversion fail closed. The valuation does not differentiate the
historical exercise payoff with respect to an observed fixing.

Positive gearing and spread are covered by the native QL cap/floor engine;
negative gearing is evaluated by the exact opposite-option/positive-gearing
transformation used by the ordinary cap/floor arithmetic. Raw QL
Cap/Floor rejects negative gearing; the transformed QL contract is the
independent reference, not an assertion that the raw engine supports it.
All-known live optionlets retain discount risk and zero projection/vol
risk. Collars, stripped or smile-dependent volatility, NPV portfolio
aggregation, nonstandard custom index definitions and stochastic
exposure are not part of this slice. Existing ordinary API behavior is
unchanged.

**Verification:** five independently constructed native QL Cap/Floor
instruments across USD, GBP and EUR, positive/negative rates, both
volatility models, live historical fixings, at-par/indexed projection,
independent/aliased curves and long/short positions. Maximum NPVs differ
by 2.91e-11 currency units. All rate and volatility leaves meet the
prior 1e-5 currency/bp or 1e-6 relative gate for h=1e-6,1e-7 and a
Richardson extrapolation of h=1e-5,1e-6. The coarse h=1e-5 finite
bump has observed nonlinear truncation up to 4.34e-5 currency/bp;
it is not treated as an exact derivative. Fine/Richardson native
errors max 2.89e-7 currency/rate-bp and 4.34e-7 currency/vol-bp.
Both NumPy and Torch are verified; normal/Black tails are checked
independently through 30 standard deviations, ATM delta/vega, shifted
negative rates and tiny positive ATM Black stddev (down to 1e-14).

## Market-quote risk: first hybrid calibration Jacobian

The deterministic graph works on **built continuous zero rates**. Market
quote PV01 is a different question: perturbing a raw deposit or swap
quote rebuilds the curve and all calibrations that depend on it. A swap
can therefore have quote risk in an upstream curve whose nodes it never
prices on directly. INGOT now supplies an opt-in, reusable quote-to-node
Jacobian for its existing typed deposit/term-swap curve recipes.

The design follows the separation in OpenGamma Strata's
[MarketQuoteSensitivityCalculator](https://strata.opengamma.io/apidocs/com/opengamma/strata/pricer/sensitivity/MarketQuoteSensitivityCalculator.html):
calibration information maps parameter sensitivities to market-quote
sensitivities. Strata is an architectural precedent only, not a runtime
or validation dependency.

```python
from ingot.aad_quotes import prepare_quote_jacobian, differentiate_swap_market_quotes

# request contains typed NativeCurveRecipe inputs, explicit market roles,
# and a deterministic native Swap portfolio with pricing selected.
curve_ids = tuple(dict.fromkeys((
    *request.market_configuration.discount_curves.values(),
    *request.market_configuration.projection_curves.values(),
)))
snapshot = prepare_quote_jacobian(market=request.market, curve_ids=curve_ids)
result = differentiate_swap_market_quotes(request=request, snapshot=snapshot)

for quote, delta in zip(result.quote_axis.keys, result.delta_per_bp):
    print(quote, delta)  # reporting currency per one-bp raw rate quote
print(snapshot.condition_number, snapshot.max_bumped_residual)

# Reuse the same snapshot for another deterministic portfolio/request
# on the identical raw market: no new curve bootstrap is necessary.
```

**Method:** retain the existing QuantLib primal bootstrap unchanged.
For each selected quote, resolve the entire declared calibration dependency
closure at signed bumps of `1e-5`, `1e-6`, and `1e-7` decimal rates. Keep the
actual asof, helper pillar/quote IDs, physical node dates and clocks, raw
quote units and calibration evidence. Let `J = dz/dq` be the Richardson
extrapolation of the coarse/middle central differences of the physical
continuous zero nodes. Validate it against the fine central difference.
Then, for existing AAD price gradient `g = dV/dz`, calculate `J.T @ g`.
This is labelled **hybrid AAD/FD rebootstrap**, not differentiation through
QuantLib or an implicit calibration adjoint. There is no matrix inverse.

The snapshot's output axes are typed and ordered by the actual topological
calibration order/helper pillars (quotes) and physical curve ID/date (nodes).
It stores immutable dated QL outputs and helper-repricing receipts for the
base and every signed bump, rejects changing axes, inconsistent quote
sources, missing/cyclic dependencies, and unexpected changes to curves
outside the bumped quote's descendant closure. Explicit dated dependency
nodes are fixed, with zero quote derivative rows. A snapshot requires
helper residuals no larger than `1e-10`, a square one-helper-per-calibrated-
node block with condition number at most `1e8`, and three-step convergence.
The refined-vs-fine (and middle-vs-fine) matrix error must satisfy an
absolute `2e-6` plus relative `2e-5` tolerance; coarse-vs-middle is allowed
the expected squared step-ratio multiple. Node plans and completed AAD
results must carry the exact snapshot curve sources and physical identities.
Only curves in the requested dependency closure are rebuilt; unrelated
market inputs remain untouched.

**Evidence:** two independently constructed coupled discount/projection
markets (GBP and EUR), each seven actual raw rate quotes and 42 signed
bootstrap receipts. Every quote was independently rebumped and repriced
using native QL VanillaSwap instruments at all three step sizes, and the
actual existing `ingot.run` path checked base PV and both directions of a
coupled discount quote. The same snapshot was reused for two distinct
individual swaps and their portfolio without additional bootstrap. A
separate test retains upstream discount quote risk even when that curve
has no direct priced nodes. Maximum two-swap PV difference is 3.64e-10
currency units; fine/Richardson quote derivative error at most 7.23e-7
currency per bp. Maximum bumped helper residual 6.78e-15, refined Jacobian
error 3.65e-9, and condition number 1.24. The 3Y discount quote affects a
2Y projection zero node by approximately -0.0104 (GBP), demonstrating
that cross-curve calibration risk is not omitted.

The present public projection helper applies to the deterministic native
swap AAD slice. This is not a sensitivity to stripped volatility, FX
triangulation, stochastic models, recalibration or non-rate quote units.
It intentionally does not modify the ordinary native or ORE dispatcher.
A persistent Jacobian can amortize the required `6 × quote_count` native
bootstrap evaluations across many trade objectives, but there is no general
performance claim. For larger markets the next step is to replace this
rebootstrap Jacobian with a reusable factorization of the calibrated
residual system, as set out below.

## Implicit calibration adjoint: one primal, reusable factorization

For the native deposit / vanilla term-swap recipe family, the hybrid
rebootstrap map now has a second implementation: differentiate the actual
calibration residual equations. The existing QuantLib primal bootstrap
still builds the exact same dated curves. A shared serial helper resolver
uses the actual QuantLib deposit value/maturity dates and `SwapRateHelper`
fixed/floating coupon schedules, named index, coupon convention, index
forecast period and discount dependency to emit immutable numerical rows.
No QuantLib object or mutable market handle enters the pricing graph.

```python
from ingot.aad_implicit import (
    prepare_implicit_calibration_adjoint, differentiate_swap_implicit_quotes,
)

# Same raw MarketInputs, curve IDs and native pricing request as above.
adjoint = prepare_implicit_calibration_adjoint(market=request.market, curve_ids=curve_ids)
result = differentiate_swap_implicit_quotes(request=request, adjoint=adjoint)

print(result.method, result.delta_per_bp, result.solve_residual)
print(adjoint.condition_number, adjoint.max_base_residual)
```

Define `F(x,q) = implied_rate(x) - q`, with `x` the physical calibrated
continuous zero-rate nodes and `q` the ordered raw calibration rate
quotes. The deposit equation uses its exact index start/end DFs and
accrual. The swap equation divides the floating coupon PV by the fixed
annuity, using the actual helper's distinct index and paid accruals and
projecting/discounting with the correct physical curves. Fixed explicit
curve dependencies are held constant. Each raw rate is solely its own
additive target here; therefore `F_q = -I` exactly. A separate Torch
Jacobian test verifies this statement.

Torch differentiates `F` on the ordered full physical node vector. The
calibrated block `F_x` must be square and nonsingular; its condition
number must not exceed `1e8`. Both the NumPy and Torch residuals at the
existing QL primal must reprice the raw quotes within `1e-10`. The
factorization is a single float64 CPU QR of `F_x.T`. For a deterministic
node-AAD price gradient `g=dV/dx`, solve `F_x.T lambda = g` using the
cached orthogonal and triangular factors, checking the scaled residual
against `1e-12`. The general formula is `V_q - F_q.T @ lambda`; for the
current node-based swap NPV `V_q=0`, so the result is `lambda` in currency
per decimal raw-rate quote. No inverse or per-trade refactorization.

The source contract retains the actual calibrated node/quote axes and
native receipts. Residual geometry is derived from those source helpers,
not accepted as caller-supplied rows, and discount/forward points are
checked against actual dated curves. The requested closure, raw market,
curve sources and completed valuation plan must still match. Deposit
settlement lags, indexed/at-par swap helper coupon modes, negative-rate
curves, self-discount and externally discounted recipes, explicit dated
fixed dependencies, and unpriced upstream calibration dependencies
are verified. Non-live/unsupported helper coupons, nonstandard products,
unknown/cyclic dependencies, changed provenance, singular/ill-conditioned
systems and failed primitive/solve residuals fail closed. Torch remains
optional for ordinary INGOT and NumPy-only residual-plan inspection.

**Evidence:** independently constructed coupled GBP and EUR markets,
each with seven raw rates. Every raw quote's native rebootstrap central
bump was checked at `h=1e-5,1e-6,1e-7`, including the public native
`run` for the coupled discount quote. Maximum fine/Richardson native
quote-risk difference is **7.17e-7 currency per bp**; maximum difference
from the independently prepared hybrid Jacobian is 5.35e-8 per bp.
The product of `F_x` and the hybrid calibrated map differs from identity
by at most 2.97e-10. Native curve residuals are below 6.43e-15 and the
largest scaled adjoint solve residual is 1.33e-18. Both individual swaps
and their combined portfolio reuse the same market factorization.

Warm CPU setup benchmark (median of five alternating repeats; same raw
market for both methods, both include the full QL primal and source
validation; excludes cold Torch import and all trade valuation):

| Raw quotes | Hybrid bootstrap states | Hybrid setup | Implicit states | Implicit setup | Speedup |
|---:|---:|---:|---:|---:|---:|
| 7 | 43 | 32.31 ms | 1 | 6.92 ms | 4.67x |
| 25 | 151 | 437.33 ms | 1 | 55.83 ms | 7.83x |

The larger constructed EUR market uses 14 deposit maturities from 1M to
15Y and a separate 3M deposit plus ten 1Y–10Y swap quote helpers. The
actual quote delta difference is at most 2.05e-8 currency/bp versus the
hybrid map. This is a small controlled setup comparison, not a claim
about end-to-end pricing or arbitrary calibration speed. Per-trade
valuations are not timed here. The hybrid implementation remains available
as a separate independent verification route.

This is an **implicit calibration adjoint through resolved equations**,
not AAD inside the QuantLib bootstrap. It supports deterministic native
swap quote risk only; no volatility surface stripping, FX triangulation,
model recalibration, scenario gradients or XVA AAD are certified by this
slice. The ordinary native pricing path continues to use QuantLib.

## First stochastic slice: fixed-CRN LGM NPV/exposure/CVA/DVA

This opt-in path extends the same physical initial zero-rate axis to the
existing **single-currency native LGM indexed-IBOR swap** scenario route.
It uses the unchanged native simulator, Sobol path IDs/order, event grid,
contractual fixing/backfill and payment logic, rate parameters and exact
process/model/curve clock conventions. The own-currency LGM state under
frozen parameters is independent of the initial dated discount curve.
The state paths are generated once and retained as immutable float64
source data. The conditional bond and numeraire are **not** held fixed:
both are recalculated in the graph at the supplied zero-rate vector.
There is no second simulated model.

```python
from ingot.aad_lgm import (
    prepare_lgm_xva, evaluate_lgm_xva, differentiate_lgm_xva,
)
from ingot.aad import NumericalBackend

# request is an existing native AnalyticsRequest with one reporting/model
# currency, explicit dated curves, manual LGM parameters, Sobol scenario
# config, static credit and simulation/exposure/XVA selected.
plan = prepare_lgm_xva(request=request)
values = evaluate_lgm_xva(plan=plan, backend=NumericalBackend.numpy())
# Graph variant supports a caller's float64 Torch zero-rate vector.
result = differentiate_lgm_xva(plan=plan, path_batch_size=128)
print(result.npv, result.cva, result.dva)
print(result.npv_delta_per_bp, result.cva_delta_per_bp, result.dva_delta_per_bp)
```

Serial preparation reuses the actual native cashflow bindings and the
shared coupon-contribution loop to resolve each requested conditional
bond's physical interpolation points, exact valuation/maturity coordinate,
`H(t)`, `H(T)` and `zeta(t)`. The graph executes that same coupon loop with
backend-neutral conditional bond, simple-forward and numeraire formulas;
there are no QuantLib calls or graph detachments in pricing. The raw
cube is `[trade, path, date]`; numeraires are `[path, date]`. Divide the
raw marks by these graph-bearing numeraires exactly once. For each legal
netting set, sum trades on each path/date **before** taking positive and
negative parts. Raw EPE/ENE are undiscounted; CVA/DVA use the once-deflated
profiles and the same static-credit right-endpoint survival decrements as
the original native route. There is no extra discount factor.

The convenience result differentiates total initial conditional NPV,
CVA and DVA, and retains all netting-set exposure profiles and XVA values.
The full graph evaluator also exposes every individual raw/deflated path
mark, numeraire and exposure profile for a caller's selected smooth
objective. Its CRN identity describes the frozen base state source, not a
claim that bumped zero inputs share the base market curve hash. Positive
part is piecewise smooth; the convenience derivative explicitly rejects
an exact-zero live net at a positive survival-decrement endpoint (even
when that cancellation may be structurally constant). A fully settled
zero mark is structural and contributes no derivative. Finite-bump
comparisons must not use Richardson extrapolation across a sign change.

Memory is bounded on the differentiation side by contiguous ordered path
slabs: each slab contributes its path sum divided by the **global** path
count. Accumulate completed scalar/profile values and derivatives, then
release that slab's graph. The immutable single-factor state is still
retained for the full path set. No per-slab quantile or PFE approximation
is attempted; a graph evaluation of an explicit full path set still
retains its full graph. This is prototype-scale CPU float64 evidence, not
a production-size memory or performance claim.

### PFE and report boundary

PFE is an output statistic, not a differentiable AAD objective. INGOT keeps
the native order-statistic convention in one backend-independent helper:

```python
from ingot.exposure import native_pfe_order_statistic

# marks are [path, date]; the result is a non-negative [date] vector
pfe = native_pfe_order_statistic(values=pathwise_net_marks, quantile=0.95, path_axis=0)
```

The selected zero-based path index is exactly
`floor(q * (n_paths - 1) + 0.5)`. This explicit half-up rule matters at a
tie, where a generic Torch nearest-quantile operation can choose a different
path through its round-to-even convention. NumPy uses `partition`; an
installed CPU Torch tensor uses `kthvalue`. Neither path changes the graph or
produces a gradient. Reports should materialize this value only after all
path slabs have been combined, then pass it to the existing ORE exposure
report composer along with EPE/ENE and source identity. In particular, a
per-slab PFE must never be averaged.

The rank convention is also explicit in pinned ORE source commit
`0b2fc17a0baa908f883808edb7b250f8c262d783`, in
`OREAnalytics/orea/aggregation/exposurecalculator.cpp` (lines 228–230) and
`nettedexposurecalculator.cpp` (lines 428–430).

The ordinary ORE XML command remains NumPy-first and does not silently
import Torch. A separate **forward-only** route now accepts the explicit
option below for supported original source-selected CCS-containing swap
portfolios (including local term swaps) with inactive CSA, source-configured LGM moving-tenor curves, and
static CVA reports:

```bash
ingot path/to/ore.xml --scenario-backend torch-cpu
```

The same raw XML, market assembly, model calibration, path IDs, contractual
fixing/reset branches and native report schemas are used. The CPU Torch
float64 conditional market applies ORE's moving-tenor grid, separate target
curve clocks and discount floor, then prices the actual source coupon and
principal cashflows. It materializes raw marks at the existing publication
boundary, divides by the source numeraire once, stores the native float32
cube and uses the existing exposure and credit calculations. The manifest
records the selected backend, device, dtype and source hashes. It is not an
AAD execution of the calibration, scenario generator or entire ORE workflow.

Other source capabilities, exercise policies or active CSA/MPOR selections
fail closed for this opt-in CLI route; they are never silently valued by
NumPy in response to a requested Torch backend. The typed AAD API remains a
separate explicit choice.

The source CPU path uses sparse row/coupon-ordinal execution. It resolves
each unique moving-curve bond and forward once per source role/date, batches
conditional arithmetic in float64 tensors, then adds the live term for each
trade in its original ordinal order. The CCS fixing/reset branch selection
and coupon arithmetic are shared with ordinary NumPy and graph valuation.
Source path batching and native publication are unchanged; no per-slab PFE
approximation is used.

Controlled shape tests on the existing five-currency, five-netting-set
raw source stress book (one CPU Torch thread, 243 dates) measured:

| Book | NumPy core | Initial per-coupon Torch | Sparse Torch core | Sparse Torch peak RSS |
|---|---:|---:|---:|---:|
| 84 trades × 2,048 paths | 13.75 s | 17.87 s | 14.36 s | 1.53 GiB |
| 1,000 trades × 128 paths | 24.20 s | 48.35 s | 23.74 s | 1.32 GiB |

The 84-trade run includes 24 CCS and 60 local term swaps. Its 41,803,776
native float32 stored marks, all EPE/ENE/PFE profile values and 90
exposure/XVA report files match the ordinary NumPy source byte-for-byte;
the XVA CSV independently matches recorded native ORE output for the same
portfolio/netting/model input bytes and a lean output configuration. The
larger book's 31,104,000 stored marks, complete profiles and all 1,006
exposure/XVA CSV files likewise match. The maximum raw float64 differences
before native storage are 1.31e-8 and 1.50e-8 respectively. The default
NumPy rerun also preserves the previous raw cube, stored cube and profile
bytes after the shared arithmetic refactor.

A full 84-trade, 128-path ORE XML CLI comparison wrote 107 identical native
format files including compressed cube/scenario outputs, NPV, cashflows,
raw/net cubes, exposure, and XVA. Logs and INGOT's backend manifest are
intentionally distinct. A separate profile on that shape reduced the Torch
path pricing phase from 8.03 to 3.88 seconds with sparse row batching. The
larger-book timings exclude heavy report cube serialization; all timings
are indicative local measurements under concurrent development workload,
not a reliable CPU speedup claim over the optimized NumPy path. NumPy remains
the default, and the optional Torch path is intended to support future
adjoint work without sacrificing source report parity.

**Independent native proof:** a GBP single swap (64 paths, 12 exact event
dates, 768 marks) and USD opposing two-trade single-net book (64 paths,
19 event dates, 2,432 marks). On the tested CPU, all raw and once-deflated
marks and numeraires were bitwise equal in both NumPy and Torch against
actual `ingot.run` native outputs. The maximum unrounded exposure
profile difference is 3.64e-12 currency and total NPV/CVA/DVA difference
3.19e-12. The ordinary native path/cube/profile/XVA hashes are unchanged
from the prior checkpoint on both books.

Every selected physical zero node was bumped at `h=1e-5,1e-6,1e-7`,
rerunning the existing native simulator each time. The state arrays
and path ordering remained exactly identical. Fine central differences
(and Richardson only when all three bump signs are stable) agree with
AAD per bp within 1.01e-7 currency for NPV, 3.10e-10 for CVA and 9.63e-10
for DVA. Direct graph gradients of a selected raw path mark, raw EPE
and deflated ENE are independently tested too. One coarse bump column
in each book crosses an exposure sign; the two finer bumps do not.
Contiguous 17-path slabs (four unequal final groups) and one 64-path
graph agree on derivatives within 1.42e-14 currency/bp.

The scope deliberately excludes multicurrency paths, FX products,
option/exercise policies, collateral/MPOR, caps/floors, PFE, float32 cube
compression, model or credit recalibration, quote bootstrap inputs and
at-par/overnight path coupons. Actual past and explicitly observed today
fixings are constants; today projected fixings are rejected rather than
frozen by accident. This is **initial built-node risk with fixed CRNs,
model parameters and credit**, not a full stochastic model calibration
adjoint. It does not modify the ordinary native/ORE API dispatcher.

## Separate stochastic derivative entry points

These explicitly prepared APIs compose independently checked pieces of the
native engine; none automatically turns a default XML or native request
into a fully differentiable recalibration workflow.

| Entry point | What varies | What stays fixed |
| --- | --- | --- |
| `ingot.aad_xva_quotes.differentiate_lgm_xva_implicit_quotes` | Resolved deposit/swap market-curve quotes, through an implicit residual adjoint, and the original physical gradient axes | Model parameters, CRNs, static credit and supported product scope. FX spot remains an explicitly oriented physical coordinate, not a bootstrap quote. |
| `ingot.aad_model_xva.PreparedCrossAssetModelXva` and `differentiate_cross_asset_model_xva` | Ordered native LGM alpha/kappa, FX sigma, interior correlation directions through regenerated CRN paths and conditional valuation | Source market curves, spots, static credit and typed local term-swap/deliverable-FX-forward economics. No CSA, MPOR, exercise or PFE derivative. |
| `ingot.aad_model_quote_projection.project_fx_model_xva_quotes` / `project_lgm_model_xva_quotes` | An already prepared model gradient projected through a verified caller-resolved Black/normal-vol basket | Other model/market factors and the fitted helper geometry. No raw ORE calibration-basket adapter or joint curve/model chain. |
| `ingot.scenario_pricing.ccs_lgm_shift_graph.OreFrozenCcsGraphPlan` / `evaluate_frozen_ccs_graph_block` | Source CCS marks and net exposure/XVA under continuous-zero parallel curve shifts and modeled domestic-per-foreign FX spots | Source geometry, calibrated model parameters, IR states, observed fixings and static credit. No joint local-swap/CCS/CSA graph or raw quote risk. |
| `ingot.aad_mpor_xva.prepare_mpor_xva` / `evaluate_mpor_xva` | Already-netted graph marks, optional graph numeraires and accumulated gap amounts | Native settled and pending collateral branches, exact closeout dates and default probabilities. True kinks fail closed. |
| `ingot.aad_exercise.prepare_frozen_exercise_cashflows` / `replay_frozen_exercise_cashflows` | Graph-bearing dated fee/coupon amounts on selected exercise paths | Native exercise decision and payment event. No derivative of optimal-stopping/refit policy. |

The market-quote bridge uses the exact validated quote-to-node closure and
checks that the supplied calibration and market identities belong together.
The model-parameter plan regenerates native ordered transitions using the
same Sobol coordinates, with an explicit memory estimate and contiguous
path slabs. Separate local model-calibration projections require resolved
helper clocks, curve and spot geometry and fitted model identity. Their
local implicit solves require finite, sufficiently conditioned systems and
small residuals. These are not a claim of every native ORE calibration
recipe, joint quote/model risk or sensitivity through active constraints.

For policy arithmetic and native test evidence, read
[the collateral/MPOR and exercise note](aad-collateral-mpor.md) and
[the source CCS physical-risk note](aad-ore-frozen-source-ccs.md).

## Staged roadmap (architecture review)

1. Continue smooth cashflow kernels with OIS compounding and additional
   European Black/Bachelier products (e.g. swaptions). Resolve conventions and branch policies
   outside graphs; verify ordinary NumPy/Torch and native oracle parity
   before broadening scope.
2. Extend the verified hybrid and implicit quote maps to additional helper
   families, other deterministic product objectives and eventually distinct
   raw volatility/model calibration chains. Preserve an independently
   validated residual equation and derivative for each helper; keep QL as
   the primal. Do not label a finite-difference Jacobian as a fully
   differentiable bootstrap or market model recalibration.
3. Extend the verified fixed-CRN native LGM stochastic slice to more products,
   larger path batches and explicitly calibrated parameters under the
   same source clocks and economic gates. The bounded model-risk and calibration-basket slices above are separate
   chains; an integrated source-driven joint market/model recalibration
   workflow remains a further milestone. Preserve net-before-sign and once-only deflation;
   validate global path-weighted objectives rather than averaged
   per-slab quantiles.
4. PFE ranking, discrete CSA margin/transfer thresholds and exercise
   switching require bump-and-reprice or an explicitly labelled frozen
   policy. Do not call a derivative of a frozen policy the sensitivity of the
   switching policy. Validate independent native conventions and numerical
   tolerances at every expansion.
5. Profile CPU and CUDA (when available) separately, including graph peak
   memory, end-to-end setup, forward/backward, and benchmark against
   the existing optimized NumPy engine and bump-and-reprice. Only
   measured, scope-matched improvements are performance claims.

The optional native two-currency rates/FX frozen-model implementation
extends the shared sparse path compiler and objective adjoint.
[Scope, FX carry derivation and independent checks](aad-cross-currency-lgm.md).
This earlier two-currency milestone does not itself implement calibration
adjoints or expand ORE XML support.

The subsequent [multicurrency extension](aad-multicurrency-lgm.md) replaces
the two-currency source limit with an explicitly ordered native LGM/FX
model and direct oriented quotes. See the newly tested scope and source
identity checks, not a claim of unrestricted original XML parity.
