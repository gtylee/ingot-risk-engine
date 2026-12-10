# Stage B: bounded sparse graph objective adjoints

**Opt-in fixed-CRN CPU float64 candidate.** The reviewed Stage A sparse forward
implementation is commit `7be5c53`. Stage B uses its exact immutable compiler,
physical dated zero-node axis, rate-state paths and date/ordinal maps. The
existing native and previous graph evaluators remain available and do not
select the sparse adjoint. Nothing changes the ORE-compatible CLI or claims
new product/model coverage.

## Design

Stage A and Stage B share the conditional bond/forward and ordered-term
value generator, as well as the exact numeraire formula. Stage A still
writes no-grad raw marks directly; Stage B accumulates functional
unique-target gather/add/index-copy (or contiguous slice concatenation),
one original coupon ordinal at a time. All writes in a subgroup have
unique targets. There is no repeated-index scatter/add, reordered coupon
sum, float32, or dummy rate division.

For each contiguous date block and contiguous path slab:

1. Recompute graph-bearing conditional discounts and forwards from the
   physical zero-rate leaves and frozen exact-date native state. Preserve
   the original actual forecast/backfill state row, physical index binding,
   period and separate date/model clocks. Recompute the numeraire as a
   function of the same zero leaves; do not freeze discounting at the base.
2. Produce complete raw marks for **all trades** on those dates/paths.
   Deflate each trade once; perform original-order legal-net sums before
   taking positive/negative parts. A fragment of a net is never clipped.
3. Use the full scenario path count as denominator for every local
   exposure/NPV contribution. Global t0 contributes NPV exactly once.
   For each global date after t0, use the original previous/current credit
   survival endpoints, even if that date is the first in a new block. No
   second discount or local-mean averaging.
4. Differentiate local NPV, total CVA and total DVA separately. Constant
   objectives (e.g. NPV away from t0) contribute zero. Reject live exact
   zero-net exposure at a credit-bearing date using the same conservative
   sign-kink semantics as the original AAD evaluator. Only materialize
   complete derivative, scalar and exposure-profile contributions after
   backward. Release the block graph before constructing the next.

Only static maps, frozen state, completed scalars, profiles and gradients are
retained across blocks. No full path cube or full portfolio/date/path graph
is kept by the objective API. The direct graph-block inspection API does
return path marks and graph-bearing profiles for one explicitly bounded
range; a caller must release that graph before inspecting the next block.
Entirely expired date blocks have structurally zero exposure and need no
objective graph.

The bound uses two separate estimates: Stage A pricing scratch (default
64 MiB) and saved tensor/graph working shapes (default 128 MiB). It shortens
path slabs automatically if a date block exceeds either shape-based
estimate; requesting a date block too large for even one path fails closed.
The maximum number of paths may also be specified. These estimates are
not hard RSS guarantees: library allocator, Python/autograd metadata,
frozen state and immutable maps, and runtime/imports are separate. Measured
RSS below includes those costs. A smaller date block is generally better
for memory; a large path slab within the budget avoids repetitive graphs.

## API

```python
from ingot.aad_lgm_sparse import (
    PreparedSparseLgmForward,
    differentiate_sparse_lgm_xva,
)

plan = PreparedSparseLgmForward(request=request, date_block_size=2)
risk = differentiate_sparse_lgm_xva(
    plan=plan,
    path_batch_size=512,
    workspace_bytes=64 * 1024**2,
    graph_workspace_bytes=128 * 1024**2,
)

print(risk.npv, risk.cva, risk.dva)
print(risk.npv_delta_per_bp, risk.cva_delta_per_bp, risk.dva_delta_per_bp)
print(risk.graph_block_count, risk.date_blocks)
```

The economic result inherits the existing typed LGM AAD result, including
source risk axis, objectives and profile axes. In this subclass the
`slab_count` is explicitly the **maximum number of path slabs in any date
block**; `graph_block_count` is the exact total independently evaluated
graphs. The result additionally validates contiguous complete date coverage,
path ranges, and estimated peak bytes per block. To inspect a particular
raw or deflated mark and its graph, use
`evaluate_sparse_lgm_graph_block(bound, zero_rates=leaf, date_start=...,
path_start=..., path_stop=...)` with a CPU Torch `SparseLgmForwardCpu`
bound to the same plan. This API requires enabled autograd, ordinary non-inference tensors and an actual
graph-bearing rate vector. The convenience objective restores autograd inside
an outer `torch.no_grad()` context, but deliberately rejects
`torch.inference_mode()`, which cannot be overridden by `enable_grad()`. The ordinary `bound.evaluate()` remains no-grad
and explicitly rejects gradient leaves.

## Numerical proof

All common and staggered benchmark state hashes and full `ScenarioIdentity`
are equal to original `97dd252` native/AAD source. Independent tests compare
**every** raw/deflated mark, numeraire and raw/deflated EPE/ENE in odd date/path
blocks against both existing native and previous graph outputs. They cover
different start/maturity schedules, multiple legal nets, named index aliases
on the same physical projection, historical and observed-today fixings,
distinct process/model/curve clocks, explicit backfill state rows, forced
memory slabs, t0-only blocks and entirely expired tails. Selected graph mark
and profile derivatives, not just aggregates, are checked against the old
graph. Exact live zero-net sign kinks fail closed.

Across the performance books, old versus sparse NPV/CVA/DVA differences
are at most 2.91e−11/2.27e−13/1.82e−12 currency, and profile differences
≤2.33e−10. All three objective derivatives for every physical curve node
agree with the earlier reviewed graph to ≤1.82e−12 currency per bp.

Independent native full bump-and-reprice proof, every shifted state array
and path/grid identity bitwise preserved:

- Staggered 20 swaps × 256 paths × 174 dates, 10 curve leaves: max error
  NPV 4.06e−8, CVA 9.85e−9, DVA 2.56e−8 currency/bp. Use h=1e−6 for
  smooth NPV; six CVA/DVA leaves stable at h=1e−6, two need h=1e−7 and two
  h=1e−8 to avoid real exposure-sign crossings. Step selection uses only
  observed native sign masks, not resemblance to the AAD result.
- Common 100 swaps × 1,024 paths × 28 dates, 25 leaves: max errors
  NPV 3.21e−7, CVA 1.62e−7, DVA 4.05e−7 per bp against existing exact
  native independent CRN receipts; h=1e−6 for smooth NPV, h=1e−8 for
  sign-stable CVA/DVA (coarser shifts really cross signs).
- The multinet alias/history unit test independently reruns all native
  curve bumps and verifies each objective at local sign-stable steps.
  The larger 4,096-path performance case is compared against the exact
  original graph and Stage A source, not a fresh all-node native FD run.

The derivative at a local smooth branch is not an arbitrary finite stress
reprice that crosses a sign kink. No fitted adjustment or loosened gate.

## Performance (all three objective gradients)

Mac CPU, Python 3.13, NumPy 2.1.1, QuantLib 1.44, Torch 2.7.1 float64 CPU.
One Torch intra-op/inter-op thread and BLAS/OMP/MKL/vecLib thread=1. Each
mode is a separate process on the same synthetic source fixture and exact
CRNs. Original comparator runs exact approved `97dd252` (one timed complete
adjoint); sparse runs twice, with both timings retained and the second
shown as warm. Setup includes source/native state and immutable geometry;
the sparse adjoint time also includes binding backend maps. This is not a
native C++ ORE risk comparison or a statistical confidence interval.

| Book | Original AAD s | Sparse first / warm s | Speed ratio (warm) | Original / sparse setup s | Original / sparse peak MiB | Original / sparse post-import MiB |
|---|---:|---:|---:|---:|---:|---:|
| Staggered 20 × 256 × 174, 10 leaves | 6.837 | .448 / .475 | 14.4× | .642 / .469 | 1009 / 291 | 782 / 64 |
| Common 100 × 1,024 × 28, 25 leaves | 1.794 | .525 / .489 | 3.67× | .138 / .179 | 675 / 339 | 449 / 112 |
| Common 100 × 4,096 × 28, 25 leaves | 11.294 | 1.998 / 1.984 | 5.69× | .149 / .181 | 543 / 271 | 317 / 45 |

- Staggered case: date-block4, max256 paths, 43 independent graphs; largest
  estimated saved graph 39.56 MB, actual total RSS includes runtime and
  static source data.
- 1,024 common: date-block2, max1,024 paths (automatically split some date
  blocks), 15 independent graphs, max estimated graph 134.19 MB (~128 MiB).
  A separate same-source date-block2 run measured .482s/298 MiB, while
  date-block4 .562s/464 MiB and date-block8 .559s/395 MiB. These are
  illustrative trade-offs rather than one fixed mandatory tuning setting.
- 4,096 common: date-block2, same max512 path slab as old comparator,
  104 separate graphs, largest estimated 70.18 MB. Lower actual total RSS
  despite quadruple path count relative to 1,024 with larger max path slab.

Stage A forward-only refactoring was also rechecked: staggered sparse
Torch warm 57.7ms and common 100×8,192×28 138.3ms (prior Stage A 63.6ms and
142.3ms); exact raw/native output differences unchanged. This is a regression
check, not a new speed claim for other products.

## Reproduce

From the isolated checkout:

```sh
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/benchmark_lgm_sparse_aad.py original --trades 100 --paths 1024 --nodes 25 --path-batch 1024 --repeat 1 --out /tmp/old.json
python scripts/benchmark_lgm_sparse_aad.py sparse --trades 100 --paths 1024 --nodes 25 --date-block 2 --path-batch 1024 --out /tmp/sparse.json --compare /tmp/old.npz
```

For the exact pre-refactor original, run the same script from a separate
`97dd252` checkout's PYTHONPATH. For staggered, pass `--trades 20 --paths
256 --nodes 10 --varied --date-block 4 --path-batch 256`. For 4,096 use
`--paths 4096 --path-batch 512 --date-block 2`. JSON receipts retain original
source/scenario identity, state digest, timings, exact profile/adjoint
comparison, and graph count/estimate; NPZ contains all objective/profile
values and gradients (small; no full cube saved).

The separate `scripts/validate_lgm_sparse_aad_fd.py` runs native full CRN
bump-and-reprice against the saved gradient NPZ. It measures both the native
Python ordered/compensated net-sign and graph-order sign masks, shrinking
only exposure-sign crossing steps:

```sh
python scripts/validate_lgm_sparse_aad_fd.py --trades 20 --paths 256 --nodes 10 --varied --gradient /tmp/sparse-varied.npz --out /tmp/irregular-fd.json
```

This proof is deliberately slower; it is not the forward or AAD timing.

## Boundaries

Same reviewed one-currency fixed/indexed term-IBOR source, explicit physical
dated curves, frozen own-currency LGM parameters and static credit. No
multicurrency, FX, overnight, options, collateral/MPOR, exercise, PFE,
float32, model/quote recalibration, or new production/ORE parity claim.
No CUDA/MPS claim. The optional Torch dependency is loaded only on a Torch
request; ordinary NumPy/native paths remain independent.

## Follow-on: two currencies and deliverable FX

The separately scoped native rates/FX increment is described in
[two-currency frozen-model LGM and FX adjoints](aad-cross-currency-lgm.md).
It graphs the initial market dependence of FX carry and both numeraires,
rather than differentiating only local pricing against frozen FX marks.
The single-currency API and evidence above are unchanged.
