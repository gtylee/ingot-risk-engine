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

Unsupported requests fail closed: overnight coupons, FX forwards, FRA,
caps/floors, non-swap products, quote bootstrap inputs, selected advanced
analytics, and stochastic XVA are not part of this slice. Existing native
pricing remains available for its supported products.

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

## Staged roadmap (architecture review)

1. Extend smooth cashflow kernels to FRA, FX forwards, OIS compounding and
   European Black/Bachelier option payoffs. Resolve conventions and
   branch policies outside graphs; verify ordinary NumPy/Torch and native
   oracle parity before broadening scope.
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
