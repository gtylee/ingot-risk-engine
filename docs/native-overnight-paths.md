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
floors and callable/CSA policies remain outside this slice. Specialized ORE XML exposure uses its own observation-interval
FixingManager pseudo-fixing update and QuantExt coupon pricer; it is not
silently mapped onto the native daily event grid.


## Optional sparse float64 adjoints

Use `PreparedSparseLgmForward` plus `differentiate_sparse_lgm_xva` for one
currency, or `PreparedCrossCurrencyLgm` for local overnight and term swaps with
deliverable FX forwards in one frozen-model multicurrency book. Existing
`SparseLgmForwardCpu` evaluates the same resolved rate graph with NumPy or
Torch CPU float64 and optionally bounded path slices. No new simulator or
model parameters are fitted.

Each date block compiles a topologically ordered prefix DAG. Published
history is an ordinary scalar root. For a released modeled fixing the
graph creates the simple forward from the physical curve and the exact
state row at that fixing date, then applies its daily factor to the previous
prefix. Identical source prefixes share nodes independent of position or
notional. The current unobserved projection ratio, explicit rate denominator
and prefix produce an additional compounded-rate row in the existing
sparse forward matrix. Payment, additive-spread, FX and ordered coupon,
trade and legal-net accumulation reuse the existing graph.

This retains a modeled fixing's curve sensitivity even after its fixing
date and after the entire coupon is known on a given path. Moving between
date/path blocks does not keep any previous graph alive: each block
recomputes the required prefix nodes, with their own saved-tensor and
working-scratch shapes counted in the existing workspace budget. Static
compiler metadata and repeated prefix rebuilds can grow with the coupon
length and number of date blocks; this is not a new large-book performance
claim. Only published at-asof history or strictly future fixings are
supported for AAD. A projected same-day fixing is supported by NumPy marks
but explicitly rejected by the sparse graph rather than detached.

Independent full QuantLib conditional marks from the preceding section
also validate the native forward results used for adjoint controls.
Two separately netted opposite CAD positions use seven paths, odd
three-path slabs and distinct rate/payment clocks, with both CVA and
DVA nonzero. A mixed GBP term swap, foreign USD configured overnight swap
and two FX forwards verifies every physical built-rate and oriented-spot
sensitivity. Fresh central bumps preserve the original rate CRNs and
credit sign branch; unit-scaled derivatives agree within the existing
absolute `1e-5` / relative `1e-6` gate. A raw mark after the final
fixing but before payment explicitly has the correct nonzero projection
derivative. Raw/deflated marks and exposure/XVA match the native reference,
with the graph workspace estimate capped at 1 MiB for these cases.

The legacy scalar LGM graph, quote/model-parameter adjoints, policy switch
risk, PFE derivatives, collateral/exercise and specialized ORE XML
backfill lanes remain separate. Term-only native scenario and sparse-plan
identities, marks and Greeks are unchanged by the new compound path.
