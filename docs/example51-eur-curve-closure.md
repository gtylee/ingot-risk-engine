# Configured EUR curve closure

`ingot.adapters.ore_eur_swap_curves.build_eur_swap_curve_closure` accepts raw ORE
curve, convention, market-data, and TodayMarket inputs plus a resolved
`pricing` market role. It takes the selected discounting and index-forwarding
section IDs and curve references from that role. The builder does not assume
literal `default`, `xois_eur`, `EUR1D`, or `EUR6M` identifiers; it verifies
the selected topology and supports the validated EUR overnight discount and
EONIA roles on one curve, followed by a separate EURIBOR 6M projection curve.

In the original Example 51 input, that topology resolves to `EUR1D` for EUR
discounting and EONIA, then `EUR6M` for EURIBOR 6M. Its source `EUR1D` curve
uses one EONIA deposit and 31 OIS quotes. The configured OIS payment lag,
annual fixed leg, Actual/360 day count, following adjustment, and backward
schedule are passed to QuantLib. The source convention's `RateCutoff=1` is
not passed by ORE's pinned `YieldCurve::addOis` helper path, so the matching
QuantLib helper uses zero lockout days. The `EUR6M` curve uses one index
deposit and 13 swaps with a distinct EUR1D discount handle; its FRA segment
has no quotes and is recorded as empty. The 50Y projection swaps extend
beyond the 30Y OIS strip, so the terminal discount segment is extrapolated
for their valuation.

Every source helper is checked by an independently priced contractual rate:
deposit discount ratio, OIS swap fair rate, or dual-curve swap fair rate. The
OIS and Euribor swaps are constructed independently from dated schedules and
named indices; their repricing does not call each helper's diagnostic
`swap()` object. The bootstrap runs in a fresh Python process so ambient
QuantLib fixing histories and Ibor coupon mode cannot change cold or cached
results or leak into the caller.

Residuals are retained per original quote ID in decimal rate units and must
be within `1e-10`. Immutable snapshots retain dated curve knots, quote IDs,
shared roles, the graph digest, selected pricing configuration, selected
curve-section IDs, and raw source SHA-256 hashes. Repeated builds with
identical source bytes return equal snapshots. The builder never adds
zero-rate quotes or accepts another required currency implicitly.

This is a bounded EUR dependency closure, not a general ORE market builder.
Other forwarding indices and non-EUR discount curves in a selected
configuration require their own supported builders. The named Example 51
input remains a regression fixture; an alternate configuration fixture checks
that different valid role and curve IDs select the same underlying quote
economics without relying on those names.
