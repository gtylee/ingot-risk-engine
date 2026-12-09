# Heterogeneous swaption calibration baskets

This is a model-calibration receipt, not a new yield-curve build or a full
simulation/XVA parity claim. A market surface is built from quoted
volatilities; the calibrated LGM alpha schedule is fitted to the premiums
of physical swaption helpers selected from that surface. The two steps have
different clocks and dependencies.

## Native ORE boundary

The independent C++ methodology is the Engine checkout
`bf423b2bfe863914618ff8062a28c58038a0d0ab`, using
`OREData/ored/model/irmodelbuilder.cpp` and
`OREData/ored/marketdata/genericyieldvolcurve.cpp`.
The hash-checked staged raw source corpus is from its committed manifest
(`0b2fc17a0baa908f883808edb7b250f8c262d783`); only the explicitly
described source mutations below are made in temporary independent cases.

ORE's direct ATM matrix selects **one volatility quote type per surface**:
Normal (`RATE_NVOL`), Lognormal (`RATE_LNVOL`) or ShiftedLognormal
(`RATE_SLNVOL`). Shifted lognormal requires a separate nonnegative
`SWAPTION/SHIFT/<qualifier>[/<quote tag>]/<swap tenor>` for each selected
underlying tenor; ORE replicates those shift quotes across all option
expiry rows. Quotes in another family or tag cannot be silently selected.
There is no mixed normal/lognormal node interpolation within one matrix.
Across currencies/surfaces the complete model calibration collection can
mix these types.

INGOT now accepts the same direct tenor displacements in
`SwaptionVolRecipe(quote_type="ShiftedLognormal", tenor_shifts=(...))`
and in selected ORE XML/source quote adapters. Each target uses the exact
same tenor/date coordinates for the source shift and volatility, and the
Black premium is preserved via Bachelier-equivalent normal volatility
inside the shared LGM fitter. The typed residual receipt exposes the
source shift and implied original volatility, not just an equivalent
normal volatility. Negative forwards are supported when both shifted
forward and strike are strictly positive; unshifted Black still rejects
nonpositive forward/strike.

Three separate clocks are explicit: variance surface clock selects the
source quote; the actual native helper's ACT/365F premium clock
determines the option standard deviation; the LGM time grid follows the
selected discount curve clock. No source displacement is a model LGM
parameter transformation.

## Native-valid mixed source gate

The opt-in integration test
`test_native_mixed_quote_types_and_helper_conventions` constructs
one five-currency ORE Exposure source market (same underlying raw source
and portfolio, four simulation paths just to invoke the true calibration).
The INGOT candidate reads the raw source only; a separate native ORE CLI
run produces an independent comparison. Changes to the temporary inputs:

| Currency | Quote units | Helper conventions |
|---|---|---|
| EUR | Normal | All four date/period expiry/term branches, 30/360 fixed and term-index floating conventions; irregular final stub, Saturday maturity adjusted, separate selected discount/projection roles. |
| USD | Lognormal | Average overnight Fed Funds, native telescopic averaging, configured settlement. |
| GBP | Lognormal | Compound overnight SONIA, native overnight conventions. |
| CHF | ShiftedLognormal | Explicit tagged synthetic displaced volatility surface; A360 surface clock; varying tenor shifts; untagged normal quotes present but not selected. |
| JPY | ShiftedLognormal | Original staged native source's displaced surface and local term-index conventions, A365 fixed/semiannual. |

The EUR expiry/term list mixes period/period, date/period, period/date and
date/date. Every original leg/index projection role is resolved from the
source; the O/N convention changes select the already defined source
AverageOIS/OIS swap-index conventions, not ad hoc averaged coupons in the
calibration module.

Result: **55 swaption helpers, all matched** to six significant digits
reported by native ORE for source vol, forward, annuity, helper premium,
discount-clock expiry time and fitted alpha. This is the native diagnostic
precision, not bitwise agreement with unreported full precision.
Maximum absolute unit-notional premium residuals were EUR 4.16e-17, USD 5.55e-17, GBP 6.94e-17, CHF 4.16e-17 and JPY 4.16e-17. The [machine-readable receipt](benchmark-results/mixed-calibration-baskets.json) records all 55 source-target coordinates, shift/vol quotes, respective clock times, source curve identities, market/model prices, alpha, native reported values and 1,442 coupon records.
A separate independent QuantLib check reconstructs each underlying
instrument and matches 552 fixed and 890 floating unit-notional coupon
dates, accruals, fixing/value dates and amounts (absolute tolerance
(2\times10^{-12})). The Python QuantLib wheel's overnight SwaptionHelper
does not apply the native fork's explicit O/N settlement lag; the
independent verification constructs a QuantLib OIS with the native source
settlement start and curve roles, then values the swaption directly.
The native CLI remains the independent source-methodology oracle.

A typed negative-forward shifted-surface regression additionally verifies
unshifted/shifted/normal premium and original-volatility residuals for
both indexed and at-par projection modes against independent QL helpers,
including a dated final stub and two different projection curves.
Missing or inconsistent tenor shift quotes, negative shift and incorrect
quote tag fail before fitting.

## Not silently claimed

- No arbitrary quote-type mixing within a surface, separate shift per
  expiry, output-vol conversion, smile/cube, unsupported off-ATM input,
  explicit parameter transformation, or arbitrary hybrid O/N and term
  swap-index convention within one surface.
- Futures, deposit, OIS, average and in-arrears/subperiod curve helpers
  belong to the discount/projection **curve** calibration basket. They
  are not substitutes for the LGM physical swaption targets. Those gates
  are separate from this receipt.
- This is direct ATM, fixed-reversion piecewise-alpha bootstrap; full
  simultaneous model fitting, or every source-vol transmission into a
  pricing/risk surface, is not established. The existing market-risk
  normal-only surface gate is unchanged.
- No full stochastic path, exercise, collateral or XVA equality is
  inferred from matching calibration premiums.

Reproduce using the staged source receipt and the explicit native ORE executable:

```sh
INGOT_NATIVE_ORACLE=1 INGOT_ORE_EXECUTABLE=/path/to/ore \
  python -m pytest -q -s tests/integration/test_native_swaption_calibration_conventions.py \
  -k mixed_quote_types_and_helper_conventions
```

The focused calibration and swaption-source suite was also run:
125 tests passed.
