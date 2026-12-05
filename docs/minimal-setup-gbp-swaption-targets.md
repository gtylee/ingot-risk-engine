# MinimalSetup GBP swaption targets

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

This is a market-target closure, not an INGOT GBP LGM fit. The current INGOT
swaption instrument compiler explicitly accepts EUR and Euribor only; GBP
LIBOR has different fixing and accrual metadata (0 fixing days, ACT/365F),
and the GBP short-index switch changes the floating tenor at 1Y. A GBP model
fit requires that currency-specific compiler and payoff support before any
alpha is calibrated. ORE's LGM engine also uses its configured proRata
floating-spread mapping, so the QuantLib targets alone do not establish ORE
model-price or native calibration parity. No native executable was run.
