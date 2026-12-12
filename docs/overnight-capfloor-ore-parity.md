# Overnight caps and floors: pricing reports and exposure cubes

An ORE pricing report and its exposure cube need not agree at time zero.
The NPV report prices on the selected today's-market curves. The classic
scenario engine rebuilds discount and index-forwarding curves on the
configured simulation tenors. Even when both use the same market role and
source quotes, sampling and reinterpolating the curves can change the
discount ratios inside a compounded coupon. INGOT compares each output to
its own native counterpart rather than replacing the cube's first row with
the ordinary NPV.

## Independent ORE XML checks

The executable at ORE revision
`bf423b2bfe863914618ff8062a28c58038a0d0ab` ran independently from the same
raw input hashes, with no native output fed to INGOT. The fixtures use
six-month globally capped or floored coupons, normal direct optionlet
quotes, and four seeded paths.

| Source case | Native ordinary report | Native cube at t0 | Checked in INGOT |
| --- | ---: | ---: | --- |
| EUR-EONIA cap, usual simulation tenors | −0.971796 EUR | −1.0114 EUR | Ordinary NPV, four coupon rows and all 325 published cube values at the source precision. The unrounded raw/deflated regression also checks numeraires separately. |
| Same cap, denser simulation tenors only | −0.971796 EUR | −0.9816 EUR | The ordinary report remains unchanged and all 325 cube values follow native ORE's simulation grid, not its ordinary NPV. |
| Started EUR-EONIA cap | −702.208543 EUR | −698.7336 EUR | Actual historical observations precede as-of. The first coupon has PV −0.6308968029 EUR and reported accrued amount −0.0346 EUR. Ordinary NPV, coupon rows and all 325 published cube values match. |
| GBP-SONIA floor | −5,460.353582 GBP | −6,723.2847 EUR | Ordinary NPV and coupon rows (including effective floor vol), plus all 325 base-currency cube values. The report's EUR NPV is −6,725.086869. |
| EUR-EONIA cap, sloped expiry vols | −1,218.330435 EUR | −1,226.2346 EUR | Ordinary NPV and coupon rows, and all 325 published cube values. |
| Long EUR-EONIA cap; explicit `CapFloor_as_Swap`, shared `libor` pricing and simulation roles | 724.892756 EUR | 730.4499 EUR | EUR6M discounting and EUR1D projection, ordinary NPV, coupon rows, all 325 published cube values and EUR 5.22 static CVA. |

The standalone overnight book selects the same typed pricing and simulation
assembly as a mixed book instead of falling into the legacy term-only
cap/floor route. Its cashflow reports publish the quoted and effective
volatilities separately. The latter expresses the smaller standard deviation
of a partially accrued overnight coupon on the time to its last fixing.

On scenario rows, ORE's constant-variance wrapper queries the original
surface using time **from the current scenario date**, not time from the
original market date. Flat volatility masked this distinction: a sloped
surface exposed a maximum serialized cube residual of EUR 579.2918 before the
clock correction. The remaining differences came from how fixing history
was updated. ORE advances the history for dates strictly before the current
scenario date, filling newly elapsed observations from the updated path.
A fixing on the current date is still a projection, even on the final
fixing date when time value is zero. Freezing it a scenario step too early
caused nine SONIA differences (up to EUR 60.6875) and one sloped EONIA
difference (EUR 0.6633). Deferring the fixing to the next update removes
those differences at the published precision.

The public command publishes the requested core NPV, cashflow, simulation
and inactive-CSA static credit outputs for these cases. Native additional
results and today's-market diagnostics remain incomplete and are identified in
the manifest. The short-option examples have no positive exposure; the
long-cap test checks nonzero CVA without collateral. PR #34 now supports
different pricing and simulation base-currency discount references for
ordinary inactive-CSA static XVA on the tested linear swap route. The
overnight cap case here uses shared discount references, so split discount
support for optionlet path valuation and XVA remains unverified. This does not
extend coverage to active collateral, daily local caps/floors, overnight
averaging, StickyDate closeout, or stochastic optionlet volatility.
