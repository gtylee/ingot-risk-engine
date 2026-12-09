# Stage A: bounded, ordered, sparse LGM forwards

This document records the forward-only gate; the separate later opt-in
[Stage B sparse adjoint](aad-sparse-cpu-adjoint.md) does not change its default routing.

**Opt-in engineering candidate.** The reviewed `97dd252` fixed-CRN AAD
checkpoint is the baseline. This slice uses the same single-currency unsecured
indexed term-IBOR swap source, native Sobol state, conditional bond/forward
formulas, raw/deflated cube conventions, netting, static credit and CVA/DVA.
The default native API and the existing graph evaluator do not select this
route. Stage A is float64 CPU forward-only: it explicitly refuses
gradient-bearing inputs. Graph date/path batching is a separate later gate.

## Why sparse ordinals, not equal schedules?

The earlier investigation found that grouping identical complete coupon
schedules was fast for synthetic common-schedule books, but still slow and
memory-hungry for genuinely different start/maturity dates. This implementation
does not depend on common schedules.

The existing swap contribution iterator now has an explicit source-resolved
coupon-term seam. It enumerates live terms in original date/trade/coupon order;
historical/observed-today fixings are constants, future index periods point to
their actual forecast or backfill valuation date, and paid coupons are absent.
The native consumer retains eager backfill evaluation and its original amount
arithmetic. The sparse compiler uses the same seam, without invoking numerical
valuation or overloading symbolic arithmetic.

- Resolve the existing native paths and exact physical discount/index bindings
  once. The prepared plan owns immutable state bytes, source identity, node
  axis, date/path order, legal netting and static credit.
- For each contiguous date block compile unique conditional bond IDs and named
  forward IDs. Each forward keeps the actual source index, forecast date,
  accrual and period, and its two physical bond IDs; those bonds retain exact
  state row, curve, node interpolation points and model geometry.
- One active term per trade/date target per **coupon ordinal**; constant and
  floating subgroups have disjoint targets. Precompute constant coupon amounts
  or signed nominal × accrual and spread. Prebind the backend int/float maps once.
- Vectorize conditional discounts and forwards for a bounded date/path block.
  Gather only existing, valid forwards and payment bonds. Each ordinal adds
  one contribution per active target, in original order; directly write a
  contiguous target run where possible, otherwise read/add/write unique
  indices. No repeated-index scatter-add, reassociating BLAS/segment sum,
  padded four-dimensional tensor, or dummy invalid division.
- Forward execution produces one raw cube directly; shared output completion
  deflates exactly once and computes the same full legal net before positive
  and negative exposure, globally weighted profiles and static credit.

Pricing scratch is budgeted conservatively from the maximum live bond/forward
and ordinal matrix shapes. Date blocks and path slabs are contiguous; the
evaluator automatically shortens path slabs to fit the configured scratch
estimate (default 64 MiB), or rejects an infeasible single-path block.
The budget is not an operating-system RSS limit. Complete returned
raw/deflated cubes, the frozen state and static maps, net/profile/output
completion and validation temporaries, numeraire arrays and the numerical
library/runtime are separate memory costs. No full path-valued bond or coupon
cache is retained.

Public source plan and bound evaluator are immutable; caller-supplied
backend buffers or geometry maps are not accepted. Shifted finite zero-rate
inputs use the **same** frozen state but recompute conditional discounts and
numeraires; the reported CRN source identity denotes the original state
coordinates, not a claim that a bumped curve is the original market.

## Measured CPU forward results

Mac CPU, Python 3.13, QuantLib 1.44, NumPy 2.1.1, Torch 2.7.1. Synthetic
GBP fixed/3M indexed-IBOR swaps, alternating direction, different notionals
and rates, 2- and 3-year maturities, one net, two separately clocked explicit
dated curves. The staggered case offsets every contract's start/maturity
and creates a much denser native fixing/payment event grid. Exactly the
same request, physical zero nodes, Sobol seed and state are used in every
mode; no C++ ORE runtime or stored native values feed the candidate.

The comparator uses the actual optimized native swap mark kernel and the
same complete raw and deflated cubes, numeraires, net-before-sign EPE/ENE and
CVA/DVA without PFE extra public reports. This is a matched numerical workload,
not a comparison of public API/CLI serialization. Every mode runs in its own
process; BLAS/OMP/MKL/vecLib threads=1, Torch float64 CPU no-grad, inter-op=1.
Five forward runs per process, warm median of last four; RSS measured before
oracle comparison and writing receipts. Timings are indicative, not a
statistical confidence interval.

| Book (trades × paths × dates) | Backend | Setup s | First forward s | Warm forward s | Import s | RSS MiB | Incremental MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Staggered 20 × 256 × 174 | Native | .228 | .720 | .716 | .225 | 112 | 32.2 |
| Staggered | Sparse NumPy | .548 | .054 | .052 | .221 | 124 | 43.5 |
| Staggered | Sparse Torch, 4 threads | .563 | .067 | .064 | .822 | 290 | 61.8 |
| Common 100 × 1,024 × 28 | Native | .118 | .194 | .185 | .218 | 184 | 104.2 |
| Common 1,024 | Sparse NumPy | .183 | .043 | .038 | .206 | 155 | 75.4 |
| Common 1,024 | Sparse Torch, 4 threads | .190 | .045 | .039 | .782 | 334 | 106.6 |
| Common 100 × 8,192 × 28 | Native | .153 | .491 | .413 | .232 | 891 | 810.5 |
| Common 8,192 | Sparse NumPy | .217 | .270 | .232 | .215 | 533 | 453.1 |
| Common 8,192 | Sparse Torch, 4 threads | .228 | .279 | .142 | .770 | 919 | 691.9 |

The date-block size was 4 for the staggered and 1,024 books, 2 for the
8,192-path book; all use the same sparse compiler and 64 MiB pricing scratch
budget. Default date-block size 4 also passed the high-path target (separate
five-run warm median .145s, peak 1,003 MiB including Torch).

**Gate:** heterogeneous sparse Torch warm forward is 11.26× faster than the
fresh native comparator; the increase after imported-runtime RSS is 1.92× the
native increase, within the 2× target. Total RSS is higher because the imported
Torch process is ~227–228 MiB, compared with ~80 MiB NumPy/native. On the high
path common book, sparse Torch is 2.90× native and 1.63× equally sparse
NumPy, with 15% lower post-import RSS increment than native. It returns
368,837,528 bytes of complete outputs (~352 MiB); state itself is only
1,835,008 bytes. Setup plus warm forward is .371s versus .566s native.
On a cold process, Torch startup still costs more; the useful gains are in
a running engine. A single forward at small scale, and even heterogeneous
low-path work, can still favor NumPy.

Earlier sweep (before the final contiguous-target write optimisation) tested
Torch intra-op 1/2/4/8 with the same date-block size 4 and 64 MiB scratch:
staggered warm .093/.075/.066/.076s; common 1,024 .055/.047/.043/.043s;
common 8,192 .440/.342/.172/.182s. With final writes, 8,192 paths/date-block2
at 4 versus 8 threads achieved .139/.156s in the separate tuning run. More
threads are not always faster.

### Numerical acceptance

All three final benchmark modes for each book have identical actual state
SHA-256 and full native scenario identity (including path IDs). All raw marks,
deflated marks, numeraires, raw/deflated EPE/ENE and NPV/CVA/DVA compared with
the exact baseline; common-book raw marks are bitwise equal, deflated max
difference 2.91e−11, numeraire 2.22e−16, profiles ≤1.17e−10, XVA ≤1.82e−12.
Staggered raw and deflated max difference 4.37e−11; CVA/DVA exactly equal.
No fitted adjustments or relaxed tolerances.

The new native term seam itself was also compared to the pre-refactor native
kernel: all complete output arrays bitwise identical in the three benchmarks.
One sequential measurement of warm native runtime before/after the seam gave
.671/.686s (staggered), .183/.191s (1,024), .432/.444s (8,192), a modest
2–4% observed overhead from exposing resolved term records; sparse is not
activated on the default route. Future integration should consider this
cost and retain original source parity.

Focused tests cover multinet staggered schedules, two index names aliasing a
physical projection curve, separate model/process/curve clocks, past and
observed-today fixing branches, explicit source forecast/backfill geometry,
odd date/path tails, shifted leaf evaluation and automatic memory-budget
slabs. The prior graph and native path tests remain independent.

## Reproduce

From an isolated checkout using actual Torch/QuantLib:

```sh
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/benchmark_lgm_sparse_forward.py native --trades 100 --paths 8192 --nodes 25 --date-block 2 --out /tmp/lgm-native.json --save-npz
python scripts/benchmark_lgm_sparse_forward.py sparse-torch --trades 100 --paths 8192 --nodes 25 --date-block 2 --threads 4 --out /tmp/lgm-sparse.json --compare /tmp/lgm-native.npz
```

For the original pre-refactor baseline, run the same development script from an
isolated `97dd252` checkout on its PYTHONPATH. Use `--varied --trades 20
--paths 256 --nodes 10 --date-block 4` for the heterogeneous case. Use
`sparse-np`, `graph-np`, or `graph-torch` to compare equivalent prepared
forward workloads. NPZ saving is off by default to avoid hundreds of MiB per
run. The receipt contains exact state hash, scenario identity, setup/forward
timing, import/total/incremental RSS and numerical differences.

## Remaining scope

This is not broad native ORE or multi-currency XVA parity. It uses the
already reviewed AAD source slice: one model/reporting currency, indexed
term-IBOR swaps, explicit dated curves, own-currency frozen LGM parameters,
static credit, ex-payment marks. No FX forward, overnight, cap/floor,
exercise, collateral/MPOR, quote/model recalibration, PFE or float32 claims.
The original graph supports only its previously reviewed local derivative
scope and sign-kink treatment. Stage B needs a differentiable bounded
date×path block implementation, complete legal netting before signs, global
path weights and fixed-CRN independent gradient validation; Stage A does not
claim that functionality.
