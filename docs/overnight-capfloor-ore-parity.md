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
| Started EUR-EONIA cap | −702.208543 EUR | −698.7336 EUR | Actual historical observations precede as-of. The first coupon has PV −0.6308968029 EUR and reported accrued amount −0.0346 EUR. Ordinary NPV, coupon rows and cube t0 are compared. |
| GBP-SONIA floor | −5,460.353582 GBP | −6,723.2847 EUR | Ordinary NPV and coupon rows (including effective floor vol), plus the base-currency cube t0. The report's EUR NPV is −6,725.086869. |
| EUR-EONIA cap, sloped expiry vols | −1,218.330435 EUR | −1,226.2346 EUR | Ordinary NPV and coupon rows, and all nine published samples strictly before the first accrual end (t0 plus two four-path rows). |

The standalone overnight book selects the same typed pricing and simulation
assembly as a mixed book instead of falling into the legacy term-only
cap/floor route. Its cashflow reports publish the quoted and effective
volatilities separately. The latter expresses the smaller standard deviation
of a partially accrued overnight coupon on the time to its last fixing.

On scenario rows, ORE's constant-variance wrapper queries the original
surface using time **from the current scenario date**, not time from the
original market date. Flat volatility masked this distinction: a sloped
surface exposed a maximum serialized cube residual of EUR 579.2918 before the
clock correction. The corrected run reproduced 324 of 325 serialized rows
in that diagnostic; one row shortly before a coupon's last fixing differed
by EUR 0.6633. The SONIA fixture likewise has some differences near fixing
boundaries (maximum EUR 60.6875 in this run). These two cases are not claims of
full-path parity; the integration assertions identify the portions compared.

The public command publishes the requested core NPV, cashflow, simulation
and inactive-CSA static credit outputs for these cases. Native additional
results and today's-market diagnostics remain incomplete and are identified in
the manifest. The short-option examples have no positive exposure and their
matching XVA CSVs are not evidence of nonzero CVA or active collateral. This
does not extend coverage to daily local caps/floors, overnight averaging,
StickyDate closeout, or stochastic optionlet volatility.
