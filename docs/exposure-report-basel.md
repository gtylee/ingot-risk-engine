# ORE exposure reporting clock and Basel horizon

ORE's exposure report time and Basel integration convention is fixed
Actual/Actual (ISDA), independently of the scenario process/identity clock.
The pinned native `exposurecalculator.cpp:75-81` uses that clock for report
weight increments, and `reportwriter.cpp` uses it for CSV `Time`. The shared
`rows_from_raw_profile` and `rows_from_deflated_profile` use the same reporting
clock but retain the profile's simulation identity unchanged.

The per-date weighted Basel metrics accrue only while the observation is at
or before contract maturity. The scalar `BaselEPE`/`BaselEEPE` in XVA retains
the last **future** observation at or before both that maturity and the native
weekend-adjusted as-of + 1 year + 4 days cutoff. Off-grid maturities are not
interpolated. Rows after maturity have zero time-weighted fields without
resetting the previously attained scalar summary. If no future observation is
eligible, the native map defaults to zero (the as-of exposure row remains
available separately).

For example, January 1 2025 as-of, April 1 Basel EE 100, July 1 Basel EE 60,
off-grid July 15 maturity, October and next January observations: the summary
is `(100*90 + 60*91)/181 = 79.8895` EPE and `100` EEPE; subsequent rows remain
zero. An ACT/360 scenario does not change these report times/weights.

Tests cover raw/deflated, trade/netting, short/off-grid maturity, no eligible
future observation, ACT/360 and ACT/365F models spanning a leap year, and
actual native-shaped `xva.csv` publication. On 8 Dec 2026 all Basel scalar
summary fields, report time axes, and time-weighted Basel report fields for
the original 1,000-path FX, FRA and cap/floor cases matched the existing fresh
native ORE outputs exactly at reporting precision. This comparison used a
separate raw-only source copy, with output files opened only after INGOT built
its own calculations. Shared MPOR netting exposure uses the same renderer.
