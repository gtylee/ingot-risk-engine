# Optional float64 tensor and AAD architecture

## First implemented slice

The ordinary `ingot.run(AnalyticsRequest)` path, ORE XML adapters, market
bootstrap, scenario engine and reports remain unchanged. The optional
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
plan = prepare_swap_npv(request)
pv_by_trade = evaluate_swap_npv(plan, backend=NumericalBackend.numpy())
result = differentiate_swap_npv(plan, device="cpu")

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
fra = AdvanceFraContract("fra-1", "EUR", "EUR-EURIBOR-3M", 1_000_000,
                         .03, True, date(2025, 4, 2), date(2025, 7, 2))
fra_plan = prepare_fra_npv(fra, context, market, configuration)
fra_aad = differentiate_fra_npv(fra_plan)
print(fra_aad.npv, fra_aad.rate_delta_per_bp)

# fx_trade is an existing typed FXForward. Its two discount curves are
# selected by configuration; the value date below is already resolved.
spot = FxSpotQuote("EUR", "USD", 1.125, "asof-source", context.asof)
fx_plan = prepare_fx_forward_npv(fx_trade, context, market, configuration,
                                 settlement_date=settlement_date, spot=spot)
fx_aad = differentiate_fx_forward_npv(fx_plan)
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
    "explicit-flat-vol", cap_trade.index, context.asof,
    .007, "normal", "A365F",
)
plan = prepare_capfloor_npv(cap_trade, context, market, configuration,
                            quote=quote, at_par=False)
result = differentiate_capfloor_npv(plan)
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
snapshot = prepare_quote_jacobian(request.market, curve_ids=curve_ids)
result = differentiate_swap_market_quotes(request, snapshot)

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

## Staged roadmap (architecture review)

1. Continue smooth cashflow kernels with OIS compounding and additional
   European Black/Bachelier products (e.g. swaptions). Resolve conventions and branch policies
   outside graphs; verify ordinary NumPy/Torch and native oracle parity
   before broadening scope.
2. Keep QuantLib as the primal curve bootstrap. After the validated hybrid
   map, implement the implicit quote adjoint using independently verified
   resolved residual equations \(F(z,q)=0\), then
   solve the adjoint system \(F_z^T\lambda=V_z\) and obtain
   \(V_q-F_q^T\lambda\). An FD Jacobian is explicitly hybrid, not a claim
   of fully differentiable bootstrap. Separate frozen-market, rebuilt-market
   and model-recalibrated risk objectives.
3. Construct graph-bearing paths with fixed common random numbers and
   frozen model parameters initially. Preserve ordered factor and source
   clocks, net *before* sign for CVA/DVA, and deflate once. Accumulate
   weighted path-slab adjoints for global objectives, not averages of
   per-slab quantiles. Calibrated model sensitivities require a separate
   reviewed chain through calibration.
4. PFE ranking, discrete CSA margin/transfer thresholds and exercise
   switching require bump-and-reprice or an explicitly labelled frozen
   policy. Do not call a derivative of a frozen policy the sensitivity of the
   switching policy. Validate independent native conventions and numerical
   tolerances at every expansion.
5. Profile CPU and CUDA (when available) separately, including graph peak
   memory, end-to-end setup, forward/backward, and benchmark against
   the existing optimized NumPy engine and bump-and-reprice. Only
   measured, scope-matched improvements are performance claims.
