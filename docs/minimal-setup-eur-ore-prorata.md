# MinimalSetup EUR source-convention LGM fit

> **Checkpoint evidence.** This note preserves the recorded scope, results and limitations of its stated implementation revision; later work may have superseded individual blockers. See [current status](current-status.md) for today’s supported scopes.

`fit_minimal_eur_ore_convention` is a separate pricing and calibration path
for the original eleven MinimalSetup EUR swaption targets. It uses the same
source-built EUR1D discount and EUR6M forwarding curves and the previously
resolved QuantLib swaption schedules and Black target premiums.

The pinned ORE builder takes its LGM term structure from the selected swap
index discount curve (`irmodelbuilder.cpp`, lines 180–182). That EUR1D curve
uses ACT/360, and ORE overrides the configured volatility grid with swaption
expiry times during bootstrap (`lgmbuilder.cpp`, lines 66–70). This path
therefore uses ACT/360 model times; its first expiry is `367/360 =
1.0194444444`, while the existing INGOT conditional-coupon fit uses
`367/365 = 1.0054794521`.

The proRata cashflow reduction follows pinned QuantExt
`analyticlgmswaptionengine.cpp`, lines 120–230. Each floating coupon's
projected at-par amount is compared with `flatAmount` on the discount curve.
The discounted difference is allocated to adjacent fixed payments using the
floating-to-fixed coupon ratio, not payment-date distance. The resulting
fixed amounts and settlement correction define a one-factor Gaussian bond
payoff. An analytic Gaussian boundary price is checked against independent
split quadrature; the mapped floating present value is checked against
QuantLib coupon amounts. This path does not use later-fixing conditional
coupon projection.

The eleven actual market premiums reprice with maximum absolute unit-price
residual `9.27e-16`. The fitted alpha values are approximately
`0.002723325978, 0.002821865103, 0.002970816386, 0.003171687950,
0.003370208686, 0.003576500594, 0.003775922856, 0.003978462290,
0.004191002063, 0.004387353640, 0.004543448635`. Only after fitting, a
read-only comparison with the saved PythonORE `calibration.xml` found maximum
absolute difference `3.36e-12` for values two through eleven. The first
saved value is rounded to eight digits and differs by `4.03e-9`; its saved
first expiry time is likewise rounded. These saved values were never inputs
to the fit.

This matches the pinned engine's clock and proRata payoff choices for this
basket. The comparison is to a historical PythonORE artifact; no fresh native
ORE calibration or broader model/path parity is claimed.
