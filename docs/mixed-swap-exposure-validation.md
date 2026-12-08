# Mixed cross-currency and ordinary IRS exposure
The original fixed/Ibor swap compiler is now shared between MPOR and
cross-currency portfolio composition; it retains full raw portfolio/fixing
hashes even when selecting a typed subset. Ordinary same-currency swaps have
only their stated coupon flows; cross-currency reset and principal terms
remain in the independent CCS compiler. The two pricing kernels consume the
same calibrated LGM scenario market, model/path identities and numeraire.
Raw marks are joined by unique source trade ID, deflated once and then
aggregated at the source netting set. Today's-market reports remain distinct
from scenario-market t0 and use the pricing role.

The native FixingManager applies updates over [previous date, current date),
including the valuation date in its first update. An ordinary coupon fixed
on the as-of date forecasts on the t0 scenario market if no observed fixing
is available; a provided fixing is used at t0. Later path rows reuse the
first update's forecast as native does. Missing prior historical fixings
still fail closed. The native Python API uses its independently explicit
`today_fixing` policy; resolved t0 fixings stay frozen, rather than inheriting
ORE's monthly update interval implicitly.

The source compiler binds the raw convention file digest. The mixed swap
pricing/market route uses standard QuantLib named indices and at-par trades
and curve helpers. It rejects explicit IborIndex or OvernightIndex
definitions, or either `useAtParCouponsCurves` or
`useAtParCouponsTrades` set to N, until those conventions can be propagated
consistently through the entire curve, calibration, trade and path closure.
MPOR's producer/consumer source is also checked before model construction.
Mutating the original funding-plus-IRS source's EUR-EURIBOR-6M index
definition or at-par-trades flag independently stops the CLI with an
incomplete manifest and no published NPV/cube/XVA rows.

## Bounded independent validation
The novel funding book from `tests/integration/novel_multicurrency` has two
EUR/USD cross-currency swaps (one reset and one non-reset) and an ordinary
EUR fixed/Ibor hedge in the same netting set, 64 paths, seed 137. The exact
native source revision is `bf423b2bfe863914618ff8062a28c58038a0d0ab`; executed
candidate first and fresh native separately on identical raw input copies.
The pinned diagnostic binary's SHA-256 is
`ae65e8687006bb1e08ceaeaf13d8f925e9a4f4f92b23b5a0a0951574bc7cf8d6`.
Both processes completed successfully.

- Three NPV rows and the four XVA/Basel rows match exactly at reporting
  precision; netting CVA EUR 15,158.42, hedge standalone CVA EUR 2,723.94.
- All 76 unpaid flow keys, types and text match, with local/base PV
  residuals below EUR 1.75e-7 and fixing residual below 1.4e-9. Exactly 18
  ordinary hedge coupon rows, zero principal rows.
- All 95 typed additional-result keys; maximum numeric difference below 5e-7.
- All 46,467 raw trade/path/date/depth rows and 15,489 net rows, maximum
  difference 0.0039 and 0.0156 respectively at native float storage precision.
- All 243 local hedge exposure rows match exactly; CCS trade exposures agree
  to native integer rounding and netting exposures to cent rounding.
- The two-CCS-only portfolio continues to pass its pre-existing fresh native
  test; no source assumptions or numeric tolerances were weakened.
- The actual requested report manifest is complete; no example-specific
  trade IDs or fixtures are used by the runtime adapter.

This establishes the mixed same-currency fixed/Ibor plus permitted CCS
composition on the existing one-counterparty, inactive-CSA, zero-MPOR
CVA-only source route. It is not a claim that active collateral, other
netting configurations, OIS, callable swaps or arbitrary cross-currency
combinations are supported by this route. MPOR's explicit
`exerciseNextBreak=N` policy remains distinguished from ordinary mixed
source contracts, where unrepresented trade actions reject.
