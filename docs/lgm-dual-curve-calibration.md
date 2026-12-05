# Dual-curve EUR LGM swaption calibration

Pass a dated discount curve and a dated Euribor projection curve to `compile_lgm_basket`, then pass the resulting instruments to `calibrate_lgm(..., projection_curve=...)`. Construct `LGMCalibrationSpec` with `source_curve_digest(discount_curve)` and `projection_curve_digest=source_curve_digest(projection_curve)`. The ORE normal-volatility quote parser also accepts `projection_curve` so ATM strikes use the projected swap forward.

The fixed-leg annuity and all coupon payment discount factors come from the discount curve. Each Euribor fixing forecasts from its index value date to index maturity date using the projection curve; the resulting fixing applies over the contractual coupon accrual. The dual-curve ATM forward is the sum of these discounted coupon amounts divided by the fixed annuity. A single-curve input retains the previous contractual-forward convention and provenance.

At exercise, the projection-bond ratio is the conditional discount-bond ratio multiplied by the deterministic time-zero projection/discount basis ratio. It matches the dated projection forward when LGM alpha is zero while retaining the discount curve's stochastic loading. Both source digests and dated values are bound to the resolved instrument and checked again for pricing and calibration. This is a deterministic-basis, one-factor model; it does not simulate an independent stochastic Euribor basis.

The dual-curve tests cover the distinct ATM rate, payer and receiver zero-vol consistency, three-bucket synthetic alpha recovery, price and quadrature residuals, and source mismatch rejection. Native ORE parity is not asserted by these tests.
