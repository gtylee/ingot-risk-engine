# Multicurrency sparse adjoint performance and ordered netting

The [multicurrency frozen-model source](aad-multicurrency-lgm.md) has exact
physical rates/FX leaves, model-order common random numbers and unsecured
NPV/CVA/DVA objectives. This experiment changes no financial model, coupon,
curve, draw or legal-net ordering. It does not add risk products or new
market/ORE compatibility.

## The bottleneck and the narrow fix

The five-currency stress fixture uses 1,000 mixed local IRS and contractual
deliverable FX forwards, two legal netting sets, 243 exact event/observation
dates and 2,048 paths. It is an explicitly constructed native typed
QuantLib-resolved source, not an original C++ ORE input. The same source,
frozen parameters/credit, stream order and path coordinates are retained
throughout. All 18 zero-rate nodes and four oriented FX spot leaves have
NPV, CVA and DVA derivatives.

The original verified candidate `20fd84b` performed the ordered net sum
by indexing each trade from the raw and deflated cube individually.
Autograd's SelectBackward allocated/scattered a full cube for each
selected row. Even late source blocks containing only 600 live payment
terms took 202ms backward, versus 235ms for the 12,000-term early block.

PyTorch CPU profiler, same t0 block (1,000 trades × two dates × 128 paths):

- 2,017 SelectBackward nodes took 201.5ms / 77.2% of the original
  profiled CPU. Much of the work was zero/fill and full-size gradient
  addition.
- Use one `unbind(0)` on each Torch trade axis. All row cotangents then
  share a single UnbindBackward, while all forward adds still occur in
  original order within each legal net, and each deflated trade
  calculation stays unchanged.
- Exact candidate `d5da9bc` removes the per-trade SelectBackward
  fan-out. Total profiled self CPU falls from 261.1ms to 60.3ms.
  Index-select gather backward/scatter accumulation now dominates
  (19.2ms scatter-add); the existing ordered net AddBackward chain
  is only about 3ms. No custom adjoint, reassociation, precision
  relaxation or manual derivative is necessary.

The NumPy route is unchanged. The new regression directly checks the
previous per-row-select reference against the new graph with interleaved
unequal legal nets, noncontiguous cube layout, odd path slabs, near-offset
marks and the numeraire graph. All raw/deflated net/profile and CVA/DVA
values match bitwise; the original gradients match. Existing exact
live-zero sign-kink rejection remains in place. The production
objective still releases each contiguous path/date graph before the
next graph; no full cube is retained. Exact d5da9bc focused regression:
304 passed, no-Torch two-shard portable 197 passed and 107 expected
Torch-only skips, zero architecture findings.

## Scope-matched numerical evidence

On the smaller independent reference book (100 mixed trades × 1,024
paths × 58 dates), before the unbind refactor, the full native fresh
bump-and-reprice comparator took 80.793s for all 22 physical axes, versus
1.112s for AAD, a measured 72.6× improvement. Base source state and FX
log hashes match. All local rates/spot Greeks pass the established absolute
or relative tolerance; the largest rate difference is 5.85e-7 per bp.
The JPY quote is measured per one full physical quote unit, so its
0.481 absolute NPV derivative difference is only 2.88e-10 relative to
a derivative of approximately 1.67 billion. The JPY credit derivative
needed a 6.8e-11 local spot step to stay in the actual native exposure-sign
branch; no derivative was fitted. A separate native all-base-path
comparison on the 100 × 128 × 243 book matched all raw marks to 2.33e-10,
deflated marks to 2.41e-10, profiles to 1.63e-9 and all aggregate
objectives exactly.

On the complete stress, all full IR and FX-log hash bytes, and the
original 128-path prefix digests, match exactly. The new stress result
matches all 66 old objective gradients (three objectives × 22 leaves)
within 7.95e-15 relative, with maximum rate gradient difference
1.20e-11 per bp and all aggregate objective differences below 1.87e-9
reporting currency. Different date/path slabs can change the last
rounding bits; the same 128-path slab produces **bitwise-identical**
objective gradients before and after the unbind. This is numerical
equivalence to the approved prior native-source adjoint at stress scale;
the large stress is **not** a new full native FD proof or ORE C++ parity
claim.

## Measured performance

Mac CPU, Python 3.13, QuantLib 1.44, NumPy 2.1.1, Torch 2.7.1 float64,
BLAS/OMP/MKL/vecLib=1 and Torch inter-op=1. Separate process per setting;
each full time is one timed prepared objective computation including
map binding and all three forward/backward objectives. Setup is measured
separately. RSS includes Python/Torch import and native source state.

### Matched representative block timings

The four exact sampled source blocks include early, middle and near-expired
dates. Second timing for each block is summed here (isolated sample only,
not an estimate of total wall time). Each matched A/B gradient array is
bitwise equal, and raw source path prefixes match.

| Paths | Date block | Torch threads | Graph budget MiB | Original s | Unbind s | Ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 2 | 1 | 128 | .924 | .125 | 7.41x |
| 128 | 2 | 2 | 128 | .727 | .111 | 6.55x |
| 128 | 2 | 4 | 128 | .596 | .105 | 5.67x |
| 128 | 2 | 8 | 128 | .960 | .137 | 7.03x |
| 256 | 2 | 4 | 256 | 1.040 | .168 | 6.20x |
| 512 | 2 | 4 | 512 | 1.980 | .301 | 6.57x |
| 512 | 4 | 4 | 512 | 2.752 | .362 | 7.60x |
| 512 | 8 | 4 | 512 | 3.651 | .422 | 8.65x |

Larger date blocks shorten path slabs at the same workspace estimate, so
the different sampled shape totals are not directly interchangeable. Full
measurement selected two dates per block.

### Full 1,000-trade, 243-date calculations

| Candidate | Paths | Threads | Date block | Max path slab | Graph budget MiB | Setup s | All Greeks s | Peak RSS MiB | Graphs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 128 | 1 | 2 | 128 | 128 | 3.261 | 26.786 | 536 | 118 |
| Unbind | 128 | 1 | 2 | 128 | 128 | 3.337 | 4.174 | 526 | 118 |
| Unbind | 128 | 4 | 2 | 128 | 128 | 3.350 | 3.578 | 532 | 118 |
| Unbind | 256 | 4 | 2 | 256 | 256 | 3.388 | 5.262 | 627 | 118 |
| Unbind | 512 | 4 | 2 | 512 | 512 | 3.388 | 8.409 | 773 | 118 |
| Unbind | 512 | 4 | 4 | 512 | 512 | 3.409 | 8.750 | 1233 | 96 |
| Unbind | 512 | 4 | 8 | 512 | 512 | 3.434 | 9.158 | 1550 | 92 |
| Original | 2048 | 1 | 2 | 128 | 128 | 3.566 | 423.451 | 997 | 1888 |
| Unbind | 2048 | 4 | 2 | 512 | 512 | 3.702 | 31.644 | 897 | 472 |

The same-shape 128-path comparison isolates the code change: 6.42× with
one CPU thread, identical objective and all gradient bytes. Thread and
workspace tuning are additional measured changes, not all being credited
to the unbind. The larger full stress covers 497,664,000 trade/date/path
coordinates, all 66 objective derivatives and global EPE/ENE profiles
without writing a giant full cube. The tuned result takes **35.346s
including source preparation**, down from 427.017s. Objective-only
speedup is 13.38× and peak RSS is lower by about 100MiB even with a
larger per-graph estimated budget. This exceeds the under-two-minute
target for this specified frozen-model risk workload. It is not a
full ORE application/report, PFE, margin, exercise, calibration or
market quote Greeks timing.

At 2,048 paths the largest estimated graph shape is 519,200,768 bytes
(495.1 MiB), not a hard guarantee of all process RSS. The actual
measured process peak already includes the native state, compiled
maps, library allocator and runtime.

## Forward objective-only benchmark

The exact tuned 2,048-path source was also evaluated without autograd
using the existing sparse no-grad block mark kernel and complete legal-net
profile/objective aggregation. The benchmark harness uses the same
472 blocks (two dates, max512 paths, 4 Torch threads). It retains no full
book cube, does not calculate PFE, and is not an additional public API.

| Same 1,000 × 2,048 × 243 source | Seconds | Peak RSS MiB |
|---|---:|---:|
| Source preparation | 3.773 | – |
| Bind static maps | .631 | – |
| Forward marks + EPE/ENE + NPV/CVA/DVA | 6.871 | – |
| Total forward objective including preparation and binding | **11.276** | 786 |
| Total AAD objective including preparation | **35.346** | 897 |

All four global EPE/ENE profile arrays match the AAD receipt **bitwise**;
aggregate NPV/CVA/DVA differ by at most 6.99e-10 currency, and all full
IR/base-FX-log and prefix state digests match. The forward calculation
is within thirty seconds on this explicitly defined frozen-model
workload; this is not a timing for full original ORE reports/raw cubes,
PFE, exercise, calibration, active collateral or quote sensitivities.

On the smaller same-source dense 100 × 128 × 243 book, complete native
NumPy `run_cross_currency_lgm` (including source preparation, actual
full raw/deflated cubes, exact PFE and all XVA output) took 1.949s,
peak 188MiB. The bounded Torch forward objective took 1.353s including
1.056s preparation, .117s binding and .179s objective; peak 277MiB
including the ~228MiB Torch import baseline. All objectives match within 7.28e-12 currency and EPE/ENE within
1.63e-9. These workloads
have different returned outputs, so this is a scope-annotated actual
timing, not a direct same-output speedup claim or an extrapolation to
1,000 trades.

## Reproduce

The bounded profile harness retains exact source digests and small
NPZ objective/gradient/profile arrays (no full valuation cube). Run in
separate source checkouts, with each measured mode in a fresh process.

```sh
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/benchmark_lgm_netting_adjoint.py --mode sample --threads 1 --paths 128 --out /tmp/sample.json
python scripts/benchmark_lgm_netting_adjoint.py --mode profile --threads 1 --paths 128 --out /tmp/profiler.json
python scripts/benchmark_lgm_netting_adjoint.py --mode full --threads 4 --paths 2048 --date-block 2 --path-batch 512 --graph-mib 512 --scratch-mib 128 --out /tmp/stress.json
python scripts/benchmark_lgm_netting_adjoint.py --mode forward --threads 4 --paths 2048 --date-block 2 --path-batch 512 --graph-mib 512 --scratch-mib 128 --out /tmp/forward.json
```

Copy the harness to the unmodified `20fd84b` checkout or run it with
that checkout's root and src first on PYTHONPATH for the original A/B
comparator. The original stress used `--threads 1 --path-batch 128
--graph-mib 128 --scratch-mib 64`. Re-run the shorter 128- and
512-path configurations before the large one on a machine whose
memory limit is unknown. The native FD comparator is separately
reproducible with `scripts/validate_cross_currency_lgm_aad.py`. The
small native full-output elapsed measurement uses the same fixture
directly, without importing Torch:

```python
from time import perf_counter
from scripts.validate_cross_currency_lgm_aad import make_book
from ingot.native_cross_currency import run_cross_currency_lgm

request = make_book("USD", 128, 10, 5, 243)
start = perf_counter()
paths, exposure, xva = run_cross_currency_lgm(request=request)
print(perf_counter() - start)
```

The comparable bounded objective harness uses
`--mode forward --groups 10 --paths 128` with the tuned settings above.
