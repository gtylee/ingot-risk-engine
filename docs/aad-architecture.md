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

## Staged roadmap (architecture review)

1. Continue smooth cashflow kernels with OIS compounding and European
   Black/Bachelier option payoffs. Resolve conventions and branch policies
   outside graphs; verify ordinary NumPy/Torch and native oracle parity
   before broadening scope.
2. Keep QuantLib as the primal curve bootstrap. For quote risk, construct
   independently verified resolved residual equations \(F(z,q)=0\), then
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
