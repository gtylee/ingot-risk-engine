# Ordered multicurrency frozen-model LGM / FX risk

The single source, shared sparse cashflow evaluator and bounded objective
adjoint now support more than two currencies. The earlier
[two-currency proof](aad-cross-currency-lgm.md) explains the exact FX carry
derivation. This increment verifies the generic extension on three and five
model currencies with independent full native INGOT fresh path simulation and
cashflow repricing. It makes **no additional C++ ORE parity claim**. A later separately tested [simple compounded overnight sparse extension](native-overnight-paths.md#optional-sparse-float64-adjoints) also supports initial-node/spot risk; the original three/five-currency evidence below retains its term-swap/FX scope.

## The explicit source

The model supplies a unique ordered list of currencies with the reporting
currency first, an LGM rate state per currency, and a direct foreign/reporting
FX factor for each remaining currency in the same order. Each model factor
has its own volatility and covariance with all other factors. The required
positive dated FX quotes exactly match that order and orientation (reporting
currency units per one foreign unit). The curve roles are physical dated
curves, with discount roles equal to the model's own curve references.
Named local IBOR projection roles may alias a discount curve and then share
one physical axis. Each rate/model/curve clock remains independently resolved.

The product scope is local fixed/term-indexed IBOR swaps and plain deliverable
FX forwards with contractual settlement dates. Both known FX delivery legs
are valued in their own currency and directly converted to reporting using
their respective modeled FX path. A foreign/foreign deliverable therefore
does not need a fabricated cross-spot or triangulated model factor. Missing
currencies, mismatched spot orientation/order, unsupported product contracts
or alternate source roles are rejected. No change is made to the default
native API / XML dispatcher.

This model is static/frozen LGM plus FX volatility and correlation, static
bilateral credit and unsecured CVA/DVA. Calibration/recalibration, credit
risk, unobserved projected-today fixing, overnight/at-par coupons, XCCY
swaps, FX options, exercise, CSA/MPOR, and PFE derivatives are outside this
scope. A native typed source may contain arbitrary model-supported currencies
and their named conventions; only the three/five-currency configurations
below are newly certified by these proofs.

## Graph and source identity

For each modeled FX pair, retain the native exact log-FX state, and graph
its initial spot shift and foreign-minus-domestic model log-discount change:

```text
log FX_j(t) = native_base_log_FX_j(t)
              + log(S_j / S_j,base)
              + delta log P_foreign_j(0,t)
              - delta log P_domestic(0,t)
```

The expression is the exact telescoping source carry change under fixed
parameters, correlations and ordered normal draws. It is not an approximation
to a separately simulated FX mark. The plan authenticates the physical
carry points against the native process-time discounts for every modeled
currency and exact date. Frozen IR/FX stream identity and exact base paths
are recorded. The physical rate-node factors precede the native ordered
spot factors in the typed risk axis. A foreign discount shock affects only
its own FX pair; a domestic discount shock affects all; an unrelated
projection or other pair's spot has no FX effect.

The sparse compiler attaches each converted local term to its exact
foreign-factor/date row; the shared backend gathers conditional bonds and
forwards on the correct rate-state rows, then that reporting conversion.
The same native-order terms, complete legal netting and once-only domestic
deflation are used across all date and path blocks. Foreign numeraires are
diagnostic graph outputs, not extra exposure discounts. Shape budgets scale
with the actual count of FX factors, and local objective graph release,
full-path global weighting and all original graph safeguards are retained.

## API

`CrossCurrencyLgmRequest` now takes an explicit ordered tuple
`spots=(spot_for_first_foreign, spot_for_second_foreign, ...)`.
The prior isolated singular `spot` field is replaced, not retained as a
compatibility facade. A two-currency source supplies a one-element tuple.
Use the same typed model, market, credit and portfolio contracts as the
two-currency example.

```python
from ingot.aad_lgm_cross_currency import (
    PreparedCrossCurrencyLgm,
    SparseLgmForwardCpu,
    differentiate_sparse_lgm_xva,
    evaluate_cross_currency_path_slice,
)
from ingot.numerical.backend import NumericalBackend

plan = PreparedCrossCurrencyLgm(request=request, date_block_size=3)
bound = SparseLgmForwardCpu(plan=plan, backend=NumericalBackend.numpy())
forward = bound.evaluate()
risk = differentiate_sparse_lgm_xva(plan=plan, path_batch_size=512)

print(risk.npv, risk.cva, risk.dva)
print(risk.npv_delta_per_bp)
print(risk.npv_spot_delta_per_unit)  # typed FX quote keys and raw quote-unit derivatives

# Exact pair orientation from the modeled source, not an inferred cross.
pair = request.model.fx_factors[0].pair
diagnostic = evaluate_cross_currency_path_slice(
    bound=bound, pair=pair, date_start=0, path_start=0, path_stop=8
)
print(diagnostic.spot, diagnostic.domestic_numeraire, diagnostic.foreign_numeraire)
```

The no-grad forward returns complete raw/deflated cube and profiles; its
memory requirement includes those full returned arrays. The gradient
objective API retains only local graphs, scalars, legal-net exposure
profiles and gradients. Use the latter for a large book when full path
cubes are unnecessary.

## Native all-bump proof

| Source book | Local swaps / FXF | Paths | Event dates | Unique physical rate leaves / FX |
|---|---:|---:|---:|---:|
| USD/GBP/EUR | 3 / 3 | 64 | 39 | 12 / 2 |
| USD/GBP/EUR/CHF/JPY | 5 / 5 | 64 | 58 | 18 / 4 |

These are explicitly constructed native typed source fixtures, not historical
ORE example files. The swaps use each currency's actual native named IBOR
index and calendar and independently resolved staggered schedules. The 5ccy
book deliberately aliases one projection to the local discount curve.
Both books include a foreign/foreign deliverable, opposing orientations,
two legal netting sets, independent curves/parameters, unequal FX quote
units, multiple vol buckets and nonzero cross-factor covariance. An
alternate EUR-reporting JPY/USD book independently checks source order.

Fresh native CRN repricing of every positive and negative physical curve
node and spot bump proves bitwise-identical IR state paths and exact grid
and path order under all bumps. It confirms the correct FX dependence
(including independent other-spot shifts) and compares every shifted
reporting-currency raw/deflated mark, exposure profile, CVA/DVA and both
numeraires for each pair. In the proof script:

| Maximum absolute difference | 3 currencies | 5 currencies |
|---|---:|---:|
| Raw marks | 9.32e-10 | 8.85e-9 |
| Deflated marks | 9.17e-10 | 8.50e-9 |
| EPE/ENE, raw and deflated | 5.13e-10 | 4.49e-9 |
| FX path | 2.45e-15 | 3.11e-15 |
| FX log path | 1.50e-15 | 8.00e-15 |
| Domestic/foreign numeraires | 2.23e-16 | 2.23e-16 |
| NPV/CVA/DVA | 5.30e-10 | 5.24e-10 |
| Rate objective derivatives per bp | 2.18e-8 | 3.60e-8 |
| Spot objective derivatives per physical quote unit | 9.81e-5 | 2.18e-4 |

Central bump steps use the independently observed native exposure sign
masks, with NPV on the smooth branch. All derivatives pass 1e-5 absolute or
1e-6 relative. The 5ccy book's NPV derivative per full JPY/USD quote unit is
about -153 million, explaining the relatively larger absolute spot unit
difference. Direct graph tests verify every spot's own derivative and
zero cross-spot derivatives. Smaller forced path blocks give the same full
objective gradients. Original two/single-currency numerical and source
tests remain in place.

## Larger-book objective timing

Mac CPU, Python 3.13, QuantLib 1.44, NumPy 2.1.1 and Torch 2.7.1 float64 CPU,
single Torch/BLAS thread. The five-currency ten-trade patterns were expanded
to 100 contracts with varied notional/rate economics and the same 58-date
source grid. At 1,024 paths, the complete NPV/CVA/DVA 22-leaf sparse
adjoint took **1.112 sec**, plus .312 sec source preparation. Total peak
RSS 341 MiB; 114 MiB above Torch import, 38 independently released graphs,
largest estimated saved working shape 88.65 MB. This is a one-run objective
measurement, not forward-only speed or native C++ comparison. The larger same-source native FD comparator and subsequent ordered-net
performance improvement are documented in
[multicurrency sparse adjoint performance](aad-multicurrency-performance.md).
A larger path/date stress uses explicit source observation dates merged
with all native QL-resolved fixing and payment events, not arbitrary axes
or an ORE example file.

## Reproduce

```sh
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/validate_cross_currency_lgm_aad.py proof --currencies 3 --reporting USD --out /tmp/three.json
python scripts/validate_cross_currency_lgm_aad.py proof --currencies 5 --reporting USD --out /tmp/five.json
python scripts/validate_cross_currency_lgm_aad.py aad --currencies 5 --reporting USD --groups 10 --paths 1024 --path-batch 512 --out /tmp/aad-five.json
python scripts/validate_cross_currency_lgm_aad.py native-fd --currencies 5 --reporting USD --groups 10 --paths 1024 --compare /tmp/aad-five.npz --out /tmp/fd-five.json
```

The receipts preserve ordered spot axes, state/FX-log digests, objective
values and derivatives, runtime, peak process RSS and largest graph estimate.
