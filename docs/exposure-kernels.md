# Exposure kernels

The `ingot.exposure` package contains pure numerical operations on immutable,
typed data. Dense mark and numeraire storage uses read-only float64 buffers. It neither prices trades nor generates scenarios. The canonical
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
