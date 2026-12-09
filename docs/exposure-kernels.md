# Exposure kernels

The `ingot.exposure` package contains pure numerical operations on immutable,
typed data. Dense raw mark and numeraire storage uses read-only float64
buffers. Explicit native-rounded deflated cubes may retain float32 buffers;
arbitrary double marks are not rounded to create them. It neither prices trades nor generates scenarios. The canonical
cube layout is `[trade, path, date]`; numeraire paths use `[path, date]`.
`numeraire_paths_from_date_path` adapts a simulator matrix in `[date, path]`
layout. Each object carries a currency, clock identifier, and ordered path IDs;
operations reject mismatched identities and grids.

`TradeMarkCube` contains raw base-currency marks. `deflate_marks` is the only
conversion to `DiscountedMarkCube`: it divides each mark by the matching
numeraire exactly once. Numeraire paths must satisfy `N(0)=1` within `1e-12`;
non-normalized inputs are rejected and must be explicitly normalized by their
producer. Raw `ExposureProfiles` and `DeflatedExposureProfiles` are distinct
types. CVA/DVA accepts only deflated profiles and does not take or apply a
second discount factor.

`aggregate_exposures` first sums each path's marks within its assigned netting
set, then computes EPE = mean(max(V, 0)), ENE = mean(max(-V, 0)) (positive
magnitude), and PFE = max(0, sorted_marks[floor(q*(n-1)+0.5)]). Quantile `q`
must be in [0, 1]. At time zero the same supplied mark distribution and
quantile rule are used; no closeout mark substitution is performed.

### Exact native-float aggregation

Native-rounded float32 cubes can use a faster reduction on a date only when
all the netting and exposure sums are provably exact in float64. A nonzero
float32 amount with binary exponent `e` (as returned by `frexp`) is an integer
multiple of `2^(e-24)` even when subnormal. For each netting set and date,
let `span` be the difference between the largest and smallest nonzero
absolute-value exponents, and let `count` be trades times paths. If
`span + 24 + ceil(log2(count)) <= 53`, every possible partial sum of the
signed original values fits in a float64 significand. This also covers the
positive and negative sums of netted paths, since they select a subset of
those original terms. Zero-only dates are exact. The final division and PFE
rank remain unchanged. All uncertified dates retain the original ordered
Python-float sums; arbitrary float64 cubes also retain that path.

The native float32 path caps date blocks at a conservative 64 MiB estimated
NumPy scratch budget, using the actual trades in each netting set and the
global path count. Blocks are at most 16 dates and at least one date; if one
date alone is larger there is no smaller date block. Immutable cube storage
and unavoidable per-date Python fallback boxing are separate from the
scratch estimate. Rechunking does not alter netting order or PFE rank.

Measured using identical saved native-rounded scenario cubes of 243 dates,
CPython 3.13.3, NumPy 2.1.1 (single-thread environment on the same Mac):

| Portfolio / paths | Reduction | Before | After |
|---|---|---:|---:|
| 84 / 2,048 | Five netting sets | 0.975 s | 0.613 s |
| 84 / 2,048 | Individual trade profiles | 1.424 s | 0.543 s |
| 1,000 / 128 | Five netting sets | 0.626 s | 0.323 s |
| 1,000 / 128 | Individual trade profiles | 1.384 s | 0.847 s |

Every EPE, ENE and PFE value was byte-identical to the unchanged public
aggregator. Separate-process peak RSS, including immutable cube materialization,
was approximately 429 MiB for both 84-trade cases and 337 MiB for
both 1,000-trade cases. These are aggregation-only measurements, not full
pricing or CLI timings. The guard-failure, exponent-boundary, signed-zero,
subnormal, finite-maximum and order-statistic cases are independently tested.

In a separate synthetic 10-trade, 100,000-path, 16-date netting-set test,
the adaptive cap used three dates per block instead of sixteen. Peak RSS
fell from approximately 308 to 239 MiB (post-materialization peak increment
86 to 18 MiB). Runtime rose from 0.070 to 0.202 seconds, reflecting the
memory-first trade-off at this scale. Evaluation produced identical
EPE/ENE/PFE bytes.

`compute_cva_dva` integrates numeraire-deflated exposures directly. For interval
i-1 to i, CVA adds `(1-R_cpty) * EPE_deflated[i] * (S_cpty[i-1]-S_cpty[i])`;
DVA applies own recovery, deflated ENE, and own survival decrement. The first
date is a valuation anchor and contributes no default interval. Dates and canonical clock
must match; survival must be in [0,1] and non-increasing. `CreditInputs` also
requires non-empty caller-supplied provenance for the survival schedule.

## Mathematical provenance

The positive-part exposure definitions and survival-increment endpoint sum are
ported as small mathematical conventions from pinned PythonORE revision
`e2dff507c`: `src/pythonore/compute/irs_xva_utils.py`, functions
`aggregate_exposure_profile_from_npv_paths` and
`compute_xva_from_exposure_profile` (especially lines 2814-2828, where
`numeraire_deflated` sets the extra discount weight to one). The rounded
order-statistic PFE index is from `src/pythonore/runtime/exposure_profiles.py`,
`ore_pfe_quantile`.

Native ORE's `OREAnalytics/orea/aggregation/staticcreditxvacalculator.cpp`
(lines 56-77) also multiplies endpoint exposure directly by recovery loss and
survival decrement, with no separate discount factor in that increment. These
references describe provenance only; this package has no PythonORE runtime
imports and only a narrow adapter from INGOT's LGM numeraires. The adapter does
not imply general scenario-market or ORE exposure parity.

The separate `ingot.collateral` package consumes raw, identity-matched marks
for discrete cash VM and frozen-collateral closeout. `exposure.closeout` adds a
separate `deflate_closeout_paths` step: it divides each raw closeout path by
`N_p(tau)` on the exact closeout date while carrying default-probability mass
keyed by default date `t`. It returns `DeflatedCloseoutPaths`, which is distinct
from `DeflatedExposureProfiles` and is not accepted by `compute_cva_dva`; the
separate `integrate_closeout_credit` consumes that type, averages positive and
negative pathwise values, and integrates the default-date probability increments
with the supplied recoveries. It does not apply another discount. See
[`collateral-mechanics.md`](collateral-mechanics.md) for the exact date, default,
gap-cashflow, and deflation conventions.
