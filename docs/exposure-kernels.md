# Exposure kernels

The `ingot.exposure` package contains pure numerical operations on immutable,
typed tuples. It neither prices trades nor generates scenarios. Matrices in
`TradeMarkCube` and `DiscountedMarkCube` use `[trade, path, date]`; numeraire
paths use `[path, date]`. All marks are synthetic base-currency values.

`deflate_marks` is the only conversion from `TradeMarkCube` to
`DiscountedMarkCube`: it divides each mark by the corresponding positive
numeraire exactly once. The distinct types keep callers from accidentally
passing already-deflated values through that conversion again.

`aggregate_exposures` first sums each path's marks within its assigned netting
set, then computes EPE = mean(max(V, 0)), ENE = mean(max(-V, 0)) (positive
magnitude), and PFE = max(0, sorted_marks[floor(q*(n-1)+0.5)]). Quantile `q`
must be in [0, 1]. At time zero the same supplied mark distribution and
quantile rule are used; no closeout mark substitution is performed.

`compute_cva_dva` uses right-endpoint integration. For interval i-1 to i,
CVA adds `(1-R_cpty) * DF[i] * EPE[i] * (S_cpty[i-1]-S_cpty[i])`; DVA applies
the analogous own survival change, recovery, and ENE. The first date is a
valuation anchor and contributes no default interval. Dates must match exactly;
survival must be in [0,1] and non-increasing.

## Mathematical provenance

The positive-part exposure definitions and survival-increment endpoint sum are
ported as small mathematical conventions from the pinned PythonORE revision
`e2dff507c`: `src/pythonore/compute/irs_xva_utils.py`, functions
`aggregate_exposure_profile_from_npv_paths` and
`compute_xva_from_exposure_profile`. The rounded order-statistic PFE index is
from `src/pythonore/runtime/exposure_profiles.py`, `ore_pfe_quantile`.
These references describe provenance only; this package has no PythonORE
runtime imports, copied engine integration, or ORE compatibility claim.
