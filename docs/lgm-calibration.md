# LGM swaption calibration

INGOT exposes two explicitly scoped LGM swaption calibration paths.

- **Typed term-Ibor calibration:** compile dated physical European swaption quotes with a configured index, fixed/floating conventions, and dated discount and optional projection curves. The compiler resolves actual fixing, value, maturity, accrual and payment dates. At-par and indexed coupon projections remain distinct even when discounting and forwarding use the same curve. Each curve may have its own clock; every market query is by date.
- **ORE source proRata calibration:** select the source swaption surface and short/long swap-index conventions from the XML market role, resolve helper geometry, then fit fixed-kappa piecewise alpha to the resulting premiums. This mirrors the native QuantExt analytic proRata payoff; it does not call ORE at runtime.

The quote's volatility clock and model clock are separate. Source ORE SwaptionHelper prices both Normal and Lognormal targets on ACT/365F. The volatility surface's own day counter and calendar determine the observed volatility lookup. Period/period helper exercise uses the selected index business-day convention and fixing calendar; an explicit source expiry stays an exact date, and a period expiry with a dated term uses the surface's option date. Source date-based terms use the native whole-month rounded swap length, independently of the resolved contractual swap end. A single IR target produces one alpha and no interior knots.

The direct source surface accepts exact Normal and unshifted Lognormal ATM quote coordinates, including a configured `QuoteTag`; it does not fall back to an untagged quote. Externally transformed output volatility, shifted surfaces, proxy surfaces and nonlinear/smile interpolation are explicitly unsupported in this source route. Lognormal targets are converted to premium-equivalent normal targets rather than equating the volatility numbers.

## Overnight swaption calibration

The source route supports compound `OIS` and arithmetic `AverageOIS` swap-index conventions where both short and long bases select the same overnight averaging mode. The selected index supplies the fixed day count in native `OvernightIndexedSwapIndex`; the long swap index supplies the spot lag and averaging mode. Both helper legs use the selected fixed payment frequency, with overnight payment lag zero and Following payments. The original OIS yield-curve convention's payment lag, rate cutoff and fixed day-count flags do not define the native calibration helper.

This route reproduces the pinned QL helper's future overnight forecast amounts. Compound coupons use the ratio of endpoint discounts less one. Native arithmetic helper coupons use telescopic dates and a zero-volatility, log-discount-ratio forecast (QuantLib's documented approximation), **not** an exact daily arithmetic-average stochastic model. The actual coupon type and averaging mode are part of the resolved instrument and its digest. O/N helpers are accepted only for the native proRata payoff; the generic conditional Ibor Gaussian pricer rejects them rather than approximating their reset economics. Mixed term/overnight bases and mixed overnight averaging modes also reject explicitly.

Independently generated native ORE baskets and QL coupon/swap valuations verify the helper geometry, market forwards, annuities, premiums and fitted alphas. Run the opt-in `tests/integration/test_native_swaption_calibration_conventions.py` with `INGOT_NATIVE_ORACLE=1` and a pinned `INGOT_ORE_EXECUTABLE`.

## Pricing and validation

Term-Ibor physical exercise uses split Gauss-Legendre quadrature with the integration divided at the exercise boundary, checking price residual, implied-vol residual, quadrature convergence and weighted tail bounds. The source proRata route instead uses QuantExt's analytic spread-to-bond-payoff mapping. Both retain explicit quote and calibration digests. `to_lgm_params` and simulation validate the bound market curves, dates, clocks and source identity. Unsupported model transformations, settlement conventions, duplicate/increasing-expiry conflicts, non-positive discounts, simultaneous reversion calibration and unbracketed roots fail closed.

## Evidence and limits

Analytic checks cover annual and semiannual fixed schedules, ACT/365F and 30/360 accruals, exercise-to-start lag, negative rates, Bachelier payer/receiver parity, implied-normal-vol roundtrip, unsupported conventions, solver failure status, and six-bucket synthetic recovery. Deterministic payer/receiver parity is tested at zero alpha on regular and holiday-adjusted Euribor periods, a non-flat curve, and ACT/360 and ACT/365F model clocks; the unit-price identity is within `1e-12`. Calibration gates remain price residual `1e-8`, quadrature convergence `1e-9`, tail bound `1e-12`, alpha absolute tolerance `1e-7` / relative tolerance `1e-4`, and implied-vol residual `1e-6` where well-conditioned.

Pinned basket: PythonORE commit `e2dff507ce68d30a8f23aa067f4a7112270bf635`, EUR 1Yx5Y ATM normal volatility `0.8%`, flat 2% curve, fixed kappa `3%`, annual fixed schedule, 30/360 Bond Basis and semiannual Euribor 6M. The underlying swap direction is **receiver**. Exact checks match expiry `2027-03-11`, effective date `2027-03-15`, maturity `2032-03-15`, market forward `0.020223709354577575` and annuity `4.616114817652424`. The resolved floating leg contains all ten coupons with fixing, value, index-maturity, accrual and payment dates. Two periods have index maturities different from their coupon payment dates: `2029-09-17` to `2030-03-15` (index maturity `2030-03-18`) and `2031-03-17` to `2031-09-15` (index maturity `2031-09-17`). The historical market par comparator uses the at-par accrual-end projection. Current typed indexed projection uses index maturities and actual payments; market forward and `projection_forward` agree under the explicitly selected projection convention. The at-par reference is retained explicitly without rewriting the fixture.

The pinned PythonORE model reports GSR sigma `0.008553475502821435`; its LGM alpha conversion is held fixed at `0.008683395941523660` throughout the INGOT comparison. The transformed expiry variance is `7.540136507726955e-5`, matching INGOT. PythonORE `Gaussian1dSwaptionEngine` prices move from `0.014732382849623471` at 64 points to `0.014728216236633847` at 12,288 points; the 6,144 to 12,288 change is about `1.22e-10`. With the same fixed alpha, INGOT's coupon-projection price is `0.0147282160410532`, a `1.96e-10` difference from the high-order GSR engine price, passing the `1e-8` unit-price gate without refitting alpha. The independent truncated-Gaussian price is `0.01472821604105245`; its difference from the public price is about `8e-16`. The weighted discounted tail bound is `2.99e-22`, and public quadrature error is `7.53e-16`. The earlier `7.10e-7` difference was produced by projecting adjusted coupons to coupon accrual-end dates; projecting the actual Euribor value-to-index-maturity period reconciles it. The pinned fixture is `tests/fixtures/calibration/eur_1y5y_gsr_receiver.json`; the unit regression uses the reported alpha as a constant and does not recalibrate it.

Reproduce the reference with `PYTHONPATH=src python tests/unit/calibration/diagnose_pythonore_gsr_price.py --reference-repo /path/to/pinned/reference`. Supply exact historical reference commit `e2dff507ce68d30a8f23aa067f4a7112270bf635`; it fingerprints the source blob (`7e7cfc9271911027726947de6f7211b012b65fe3`), reads it with `git show`, and launches a separate Python subprocess. The diagnostic records fixed and floating cashflow details, state/numeraire and conditional bond values, and an independent truncated-Gaussian option integral. It invokes no native ORE executable. GSR sigma is not equated to INGOT alpha; expiry variance is reconciled and the distinct engine-price convention remains separately identified.

## ORE XML exercise-boundary convention

For the supported ordinary, inactive-CSA swap and FX-forward XVA route, the
source-calibrated proRata LGM helper uses the native QuantExt exercise-boundary
search: QuantLib Brent, followed by the native Bisection-derived starting
guesses when needed. This is a numerical convention for the **calibration
swaption**, not a change to trade exercise, schedules, cashflows, or market
quotes. Both binary32 and explicitly requested binary64 cube storage use the
same fitted model.

The existing bounded alpha bootstrap takes its first probe from the first
volatility value of the selected source LGM block. It inherits a complete
default block only when the currency-specific block is absent. An
unpriceable trial can narrow the search, but cannot change the helper
objective. A nonpositive target cannot use a relative-price objective; an
unbracketed fit or failed source relative-price RMSE check fails explicitly.
Native Python and other XML pricing and calibration routes retain their
existing numerical policy.
