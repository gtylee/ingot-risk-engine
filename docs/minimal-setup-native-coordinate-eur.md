# MinimalSetup source-clock EUR comparison

> **Checkpoint evidence.** This note preserves the recorded scope, results and limitations of its stated implementation revision; later work may have superseded individual blockers. See [current status](current-status.md) for today’s supported scopes.

`run_minimal_setup_native_coordinate_eur` prices the unchanged original
`Swap_20y` on the raw EUR1D discount and EUR6M projection curves. Its EUR LGM
volatility is fitted to eleven raw swaption targets with the pinned ORE
`proRata` floating-spread mapping and an ACT/360 model clock. It uses the
original 81 six-month observation dates and adds every fixing and payment
date to the simulation grid. The pricing ledger records ex-dividend marks and
paid coupons separately.

The source-coordinate formulas are the LGM `numeraire` and `discountBond`
identities in `QuantExt/qle/models/lgm.hpp` lines 205–223. A single EUR
Gaussian state is simulated under its LGM measure. The original ORE joint
EUR/GBP/FX dynamics, Sobol Brownian bridge draws, and closeout conventions are
outside this route. Credit metrics use the original CPTY_A and BANK survival
curves and recovery rates, with deflated exposure at each default interval's
end date. They are seeded INGOT diagnostics, not native CVA/DVA parity claims.

The zero-volatility route accepts `alpha_override=(0.0,)*11` solely for
deterministic identities; it does not re-calibrate the source market. Tests
verify time-zero swap NPV, bond/numeraire identities, all 81 observation-date
cum-dividend gains against declared five-standard-error limits, deterministic
gain, maturity marks, and seeded credit reproducibility.
