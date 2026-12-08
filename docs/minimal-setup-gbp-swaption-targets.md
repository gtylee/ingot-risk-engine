# MinimalSetup GBP swaption targets

> **Checkpoint evidence.** This note preserves the recorded scope, results and limitations of its stated implementation revision; later work may have superseded individual blockers. See [current status](current-status.md) for today’s supported scopes.

`build_minimal_gbp_swaption_basket` reads the pinned PythonORE MinimalSetup
inputs and validates the selected default GBP discount, forwarding, swap-index,
and swaption-volatility roles. The raw market contains one GBP ATM normal-vol
observation: `SWAPTION/RATE_NVOL/GBP/1Y/1Y/ATM = 0.0015`. The curve configuration
creates a flat normal `ConstantSwaptionVolatility`, so the eleven configured
expiry/term points are evaluations of that observed surface, not eleven
independent observations.

The 1Y swap tenor selects `GBP-CMS-1Y`, with the GBP LIBOR 3M index. Longer
tenors select `GBP-CMS-30Y`, with GBP LIBOR 6M. Both project from the source
GBP6M zero curve and discount with the source GBP1D curve selected through
GBP SONIA. The fixed leg is semiannual, UK Modified Following, ACT/365F.
QuantLib's `SwaptionHelper` resolves the dates and ATM forward. Each helper's
normal market price is checked against an independent Bachelier calculation
using its resolved annuity and ACT/365F volatility expiry. For the pinned
source, the maximum absolute unit-price difference is `3.84e-16`; the first
and last target prices are `0.008798965543339279` and
`0.0015920676027540266`.

The GBP adapter compiles separate immutable instruments from the QuantLib
helpers, including GBP LIBOR fixing and accrual metadata (0 fixing days,
ACT/365F) and the 3M short-index switch at 1Y. INGOT's generic Gaussian
conditional-coupon pricer then fits piecewise alpha to all eleven actual
market premiums with fixed kappa `0.03` on an explicit ACT/365F model clock.
With a declared alpha upper bound of `0.2`, order-32 quadrature, and 40
bracket steps, the maximum unit-price residual is `1.44e-13`, maximum
quadrature difference `1.24e-16`, maximum discounted tail bound `9.20e-22`,
and maximum implied normal-vol residual `2.35e-14`. The fitted alpha values
are approximately `0.00195831, 0.00203135, 0.00214174, 0.00229013,
0.00243801, 0.00258770, 0.00273885, 0.00288761, 0.00303882,
0.00319058, 0.00330586`.

This is an INGOT model fit, not an ORE engine calibration claim. INGOT's
conditional at-par floating projection differs from ORE's configured proRata
floating-spread mapping. The ACT/365F model clock here is explicit and has
not been equated to ORE's internal calibration time mapping. Source zero
curves, volatility expiry times, and model times retain separate provenance.
No native executable was run.
