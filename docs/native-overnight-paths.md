# Native overnight conditional marks

The typed native numerical scenario route supports simple compounded
overnight swaps using a standard or request-configured index, with the source
index's fixing lag and actual adjusted coupon dates. It uses the same
risk-neutral LGM/FX scenario market, legal netting and once-only domestic
numeraire deflation as term swaps. A multi-currency local swap / deliverable
FX-forward portfolio may contain overnight, fixed and term-IBOR legs.

## Coupon and event geometry

The serial compiler obtains each coupon's full daily value dates,
fixing dates, index weights and coupon accrual from QuantLib, with
no compressed dates and no mutable QuantLib handles in the geometry.
It validates exact contiguous index value/maturity dates and requires all
future fixing dates on the scenario event grid. The configured observation
dates remain separately recorded. Payments expire on their event date.
Adding daily fixing events changes the simulation grid and hence can change
the native seeded Sobol paths; it is not the same stream as a coarser grid.

For fixing dates already released by the current event, multiply the
historical or path-realized daily factors in original order:

\[
C_t=\prod_{j:\,f_j\le t}(1+\delta_j L_j(f_j)).
\]

Historical fixings come from the request; projected asof fixings and future
observations come from their own exact scenario-date projection curves.
For the remaining contiguous value-date interval, QuantLib's ordinary
compounded forecast telescopes to the ratio of conditional discounts:

\[
F_t=\frac{P_{\mathrm{proj}}(t,v_i)}{P_{\mathrm{proj}}(t,v_n)}.
\]

The local sign-aware amount is
\(
s N\tau_{\mathrm{coupon}}[(C_t F_t-1)/\tau_{\mathrm{rate}}+\mathrm{spread}]
\), multiplied by the selected discount bond and, where applicable, FX spot
at the observation's path state. The resolved rate denominator is explicit:
public QuantLib 1.44 uses the index observation clock while some forks use
the coupon accrued clock. An isolated all-future numerical capability check
at serial compilation chooses exactly one of those conventions without
changing evaluation date or loading any history. Unknown normalization fails
closed; the chosen basis and accrual are retained in the immutable geometry
and the native scenario identity. The coupon always pays on its own accrual
clock.

## Evidence and limits

Independent QuantLib coupons reprice the full native conditional curves and
daily histories for a configured Canadian overnight index with a one-day lag,
different index/payment day counts, partial history across the 2024 leap day
and Easter holidays, projected and observed asof, and a two-business-day
payment lag. Negative-rate, two-overnight-leg swaps also reconcile.
A mixed GBP term swap, USD configured overnight swap and two deliverable
FX forwards verifies foreign mark conversion and shared-net XVA; raw
and deflated exposures and credit integrals are independently recomputed.

This is **conditional coupon repricing**, not a claim of a new arbitrage-free
expectation formula for arbitrary stochastic basis/payment delays. The
ordinary native NumPy path uses ex-payment marks and right-endpoint static
credit integration over the effective daily grid. Lookback, rate cutoff,
averaging, daily spread compounding, mismatched effective fixing lag, caps,
floors, callable/CSA policies and the overnight AAD graph remain outside this
slice. Specialized ORE XML exposure uses its own observation-interval
FixingManager pseudo-fixing update and QuantExt coupon pricer; it is not
silently mapped onto the native daily event grid.
