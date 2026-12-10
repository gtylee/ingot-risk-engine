# Two-currency frozen-model LGM and FX adjoints (baseline proof)

The original isolated two-currency result at commit `2ec8959` is the
proof documented below. Its current generic descendant uses the ordered
`spots` tuple and explicit diagnostic `pair`; see
[multicurrency extension](aad-multicurrency-lgm.md) for current API and scope.
The historical boundaries and benchmark figures here refer to the reviewed
two-currency baseline, not the wider candidate.

This opt-in increment extends the existing sparse CPU float64 evaluator to
a correlated rates/FX book. It is a **native typed INGOT** source and an
independent full native NumPy revaluation comparison. It does not extend
the ordinary API or ORE XML dispatcher, and is not evidence of matching a
fresh C++ ORE run.

## Supported economics and inputs

Use exactly two ordered model currencies. The first is the domestic
reporting currency. The second is foreign. The single FX factor and
positive initial spot are explicitly oriented: units of reporting currency
per one unit of foreign currency. The source has:

- Local fixed/term-IBOR swaps in either currency, with explicit named
  projection curves, contractual index projection periods and actual
  observed or historical fixings.
- Plain deliverable FX forwards, bought and sold contractual currency
  amounts, contractual maturity settlement. Either contractual
  orientation is supported; one oriented market spot determines conversion.
- Two LGM rate states, one correlated log-FX state, explicit fixed model
  parameters and correlation, physical dated log-linear discount curves
  and the original native simulation grid and seed.
- Static credit, legal netting sets and unsecured discounted CVA/DVA.
  The pricing and model discount roles agree for both currencies. The same
  physical curve may also serve a named projection role; it then owns one
  set of zero-node leaves.

The rate and FX risks are initial built-node/spot risks holding parameters,
correlation and credit fixed. They are not quote-bootstrap, model
recalibration or credit sensitivities. There is no PFE derivative, CSA/MPOR,
exercise, XCCY swap, at-par indexed coupon, overnight coupon, alternate
settlement inference, more-than-two-currency graph, moving ORE curve
interpretation or implicit FX triangulation in this increment. These are
deliberate capabilities, not automatic fallback paths. Today's projected
fixing is rejected rather than silently held constant.

## Why the FX path has a derivative

A simple conversion of a foreign swap using a detached simulated FX mark
would miss a material part of its sensitivity to the model discount curves
and the initial spot. Instead, the native cross-asset transition supplies
the exact states and source dependence.

For domestic and foreign model discount curves, write
(P_d(0,t)) and (P_f(0,t)). For fixed parameters and correlation, the
native rate-state updates and the remaining log-FX transition terms do not
depend on these initial curve values. Only the deterministic carry of
the FX transition changes with a curve shock:

```text
log carry(a,b)
  = log(P_f(0,b)/P_f(0,a) * P_d(0,a)/P_d(0,b))
```

Its change telescopes over the exact grid. Preserve the native base log-FX
path and add its deterministic graph offset, at each native simulation date:

```text
log(S_new(t)) = log(S_base(t))
              + log(S0_new / S0_base)
              + [log P_f,new(0,t) - log P_f,base(0,t)]
              - [log P_d,new(0,t) - log P_d,base(0,t)]
```

The carry geometry is compiled from the same physical zero-node axis as
conditional pricing, and its values at each simulation date are
authenticated against the native process-time curve. Independent
model/process/curve clocks remain separate. A projection-only shock does
not move FX unless its physical curve is also the model discount curve.
A spot shock changes the log starting level. Both currency numeraires can
be inspected on the graph; legal reporting-currency exposure uses only
the domestic numeraire.

The native rate states, source order and innovations are not regenerated
inside a graph. This is justified by their independence of the shocked
market coordinates under this particular frozen model, and verified by
fresh native full path re-simulation of every tested bump. No rate state
is frozen without this source condition.

The existing sparse compiler resolves coupon and payment order, forecast
and backfill state rows, currency-specific conditional bonds and named
curve/index bindings. It uses signed local amounts and discounts, then
converts each foreign discounted flow with the graph FX value at its
observation date. Both contractual FX legs use the same cashflow generator.
There is no additional product formula or simulator. All trade marks are
complete before legal-net sums; signs are taken only on whole nets, and
the domestic deflator is applied once.

## API and units

```python
from ingot.aad_lgm_cross_currency import (
    CrossCurrencyLgmRequest,
    PreparedCrossCurrencyLgm,
    SparseLgmForwardCpu,
    differentiate_sparse_lgm_xva,
    run_cross_currency_lgm,
)
from ingot.numerical.backend import NumericalBackend

# Construct request from existing native typed context, portfolio, market,
# market configuration, model configuration, scenario and credit objects,
# and one explicitly oriented dated FxSpotQuote (now an ordered spots tuple).
plan = PreparedCrossCurrencyLgm(request=request, date_block_size=3)

bound = SparseLgmForwardCpu(plan=plan, backend=NumericalBackend.numpy())
forward = bound.evaluate()
risk = differentiate_sparse_lgm_xva(plan=plan, path_batch_size=128)
native_paths, native_exposure, native_xva = run_cross_currency_lgm(request=request)

print(risk.npv, risk.cva, risk.dva)
print(risk.npv_delta_per_bp)
print(risk.npv_spot_delta_per_unit)
```

The original two-currency physical risk vector has ordered zero-rate nodes followed by the
single oriented spot. `*_delta_per_bp` includes only the rate nodes;
`*_spot_delta_per_unit` returns the typed spot key and derivative per one
physical quote unit (not per bp or per relative percent). The graph-block
API accepts the complete `factor_values` vector for a two-currency plan.
`evaluate_cross_currency_path_slice` exposes oriented FX log/spot and both
numeraires for the exact contiguous date/path slice, with source identity.
Inference tensors/mode, invalid shapes, non-positive spot and unsupported
source roles fail closed.

The complete forward API retains raw/deflated arrays. The objective API
does not retain the full graph or full cube: contiguous date and path
blocks retain all trades/nets, globally weight NPV and credit contributions,
release the local graph and keep only completed gradients and profiles.
Scratch and graph saved-shape estimates are budgets, not allocator RSS
guarantees. No per-batch quantile averaging.

## Independent native proof

The runnable test fixture uses 4 mixed trades (two irregular local IRS and
two deliverable FX forwards with opposing contractual orientations), two
legal netting sets, 64 paths, 22 event dates, four separate physical curves,
eight node leaves and one spot. Explicit clocks differ. Nonzero correlation
between the two rate and FX factors is retained. Both GBP and USD reporting
orientations are tested as separately constructed sources, not simply
inverted output tables.

Fresh native path simulation and full cashflow repricing were run at the
base and every positive/negative rate/spot bump. Native rate state bytes,
source path IDs and grid dates are exactly preserved for each bump. The
base raw marks are bitwise identical, and maximum absolute differences
across the full bumped paths and both reporting orientations are:

| Quantity | Max absolute difference |
|---|---:|
| Reporting-currency raw marks | 9.32e-10 |
| Reporting-currency deflated marks | 9.03e-10 |
| EPE / ENE profiles (both raw and deflated) | 2.21e-10 |
| Oriented FX spot | 1.56e-15 |
| Log FX | 9.44e-16 |
| Both numeraires | 2.23e-16 |

Independent central bumps compare all nine gradients for NPV, CVA and
DVA. NPV uses (h=10^{-6}); the credit gradients use sign-stable native
local steps, chosen by actual net sign masks and not by closeness to AAD.
The test tolerance is 1e-5 reporting currency (per bp or physical spot
unit as appropriate) or 1e-6 relative. Across the two reporting orientations:

| Objective | Max rate error / bp | Max spot derivative error / unit |
|---|---:|---:|
| NPV | 1.63e-8 | 3.27e-5 |
| CVA | 4.43e-11 | 2.52e-7 |
| DVA | 3.37e-11 | 1.67e-7 |

The NPV spot derivative is about 349k units in the GBP-reporting example;
only the absolute spot error looks larger due to the different units.
Separate tests validate the graph FX and both numeraire derivatives,
physical discount/projection aliasing and an FX-only portfolio. Native
single-currency ordinary API behaviour was checked before and after the
shared source refactoring: both source-oriented fixtures retain bitwise
state, numeraires, raw/deflated marks, all profiles, PFE and XVA, including
the exact ScenarioIdentity.

## Staged risk computation

Mac CPU, Python 3.13, NumPy 2.1.1, QuantLib 1.44, Torch 2.7.1 float64 CPU,
one Torch intra/inter-op and BLAS/OMP/MKL/vecLib thread. Each measurement
is a separate process, one timed computation, with the same original 4
trade patterns expanded to 20 trades with varied economics. Both columns
include all three objectives and all nine Greeks. AAD includes map binding
and forward/backward; native central bumps include fresh native path
simulation and full revaluation (one base plus two sides for each factor,
and smaller sign-stable steps if needed). Both setup columns include
preparation of the shared source plan. Neither time is forward-only.

| Paths | Max AAD path slab | Setup AAD / FD s | Objective AAD / FD s | Ratio | Peak AAD / FD MiB | Incremental AAD / FD MiB |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 512 | .052 / .051 | .0457 / 1.392 | 30.5x | 242.9 / 94.2 | 16.1 / 13.8 |
| 1024 | 512 | .058 / .058 | .1016 / 2.106 | 20.7x | 250.0 / 122.1 | 23.1 / 41.8 |
| 1024 | 128 | .058 / .058 | .1890 / 2.106 | 11.1x | 243.0 / 122.1 | 15.7 / 41.8 |

Incremental RSS is above the process's import baseline (Torch ~227 MiB;
native NumPy ~80 MiB). At 1024 paths the smaller slab retains 56 independent
graphs serially, largest estimated 4.64 MB, versus 14 graphs and 18.55 MB
with the larger slab. All rate gradients agree with actual fresh native
central bumps to 8.46e-8 currency/bp, spot gradients to 3.84e-5 currency/unit
(NPV spot derivative ~1.813m). This is measured risk-computation speed,
not a statement about native C++ ORE, a production workload, or higher
currency counts.

## Reproduce

```sh
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/validate_cross_currency_lgm_aad.py proof --reporting GBP --out /tmp/gbp.json
python scripts/validate_cross_currency_lgm_aad.py proof --reporting USD --out /tmp/usd.json
python scripts/validate_cross_currency_lgm_aad.py aad --groups 5 --paths 1024 --path-batch 512 --out /tmp/aad.json
python scripts/validate_cross_currency_lgm_aad.py native-fd --groups 5 --paths 1024 --compare /tmp/aad.npz --out /tmp/native-fd.json
```

Each receipt contains exact state and base FX-log hashes, objective values,
gradients and timing/RSS. The proof commands check every base and bumped
mark and numeraire; native FD mode checks all Greeks but does not retain
all shifted marks for comparison. Torch is optional for ordinary INGOT
and all NumPy-only source/forward work.
