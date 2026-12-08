# Bounded numerical edge stress

Baseline: `5dbffe66170efa75c1b4b5455bdfb500b280a613`. This is a numerical
stress lane, not a MarketRisk or complete native ORE gate. Existing raw fixture
contracts, configured paths, deterministic references and independent analytical
moment calculations are retained. No production valuation code was changed.

## Reproduce

```sh
PYTHONPATH=src python -m pytest -q tests/unit/test_numerical_edge_stress.py
PYTHONPATH=src python scripts/validate_numerical_edges.py --sweep --output numerical-edge-receipt.json
```

The ordinary unit module contains 112 passing tests. The separate audit exits
1 for a numerical failure. It intentionally remains outside the unit suite
until the defects are remedied; there is no numerical xfail waiver.

## Results

| Case | Evidence | Result |
| --- | --- | --- |
| Negative discount/forward curves and historical fixings | Copy the raw `scenario_eur_swap` fixture; replace four direct zero quotes, four deposit/FRA/swap projection quotes, and two fixings with negative values. All four bootstrap residuals <3e-15. Ordinary and seven-path zero-alpha PV match independently summed signed cashflow DCF within `2e-7` currency units. | Pass, raw input variant |
| Short/long floating coupon stubs under negative rates | Two variants of one source coupon retain original named-index value/maturity, change coupon accrual end by -75/+55 days, and delay payment by seven days. Both match analytic signed DCF within `2e-8`. | Pass, kernel-only |
| Negative strikes/rates with zero/near-zero normal vol | 15 normal physical European swaption cases from rates -3%, -1.5%, near zero and vol `[0, 1e-14, 1e-8, .001, .01]`; payer/receiver parity and QuantLib formula comparison. Four normal optionlet intrinsic/ATM cases. | Pass in tested region |
| Covariance under singular/near-singular 3-factor rates/FX | 90 cases (zero or tiny rate/FX vol, high or signed-singular correlations, one-day to 20y intervals), analytic degree-two independent quadrature at zero kappa; ordered factor reconstruction. | Pass |
| No volatility and negative-rate FX carry | 17 paths, two currencies, exact rank-one correlation, all zero vol. Every path follows deterministic carry; inconsistent/non-PSD model correlation rejected. | Pass |
| Near-offset net and global PFE | 17 paths, ±100m original double marks; independent scalar expected raw and individually rounded native float32 profiles, all four quantile levels. A 1-unit residual deliberately disappears at native storage precision. | Pass; rounding is native behavior |
| Nine-factor ordered covariance factor | See below. | **Open P1** on singular/extremely near-singular source models |
| Deep OTM Bachelier unit payoff | See below. | **Open P2** on tail sign and precision |

The tested negative-rate source variant's ordinary swap PV is approximately
-215,425.7791. The source's original portfolio XML is unchanged; no native ORE
executable is called. Stub checks validate already-resolved cashflow geometry,
not every ORE XML schedule import route. Unsupported schedule/payment/index
conventions remain fail-closed rather than presumed covered.

## P1: ordered flexible Cholesky can manufacture variance

A deliberately extreme but mathematically valid five-currency source model
has exact signed rank-one correlation, essentially zero CHF/JPY rate vol, and
nonzero USD/GBP/EUR rate and FX vol. At a one-month step the supplied covariance
is PSD up to roundoff (minimum eigenvalue `-1.26e-20`). GBP/CHF log-FX variance
is `0.003333319452177337`; INGOT's flexible factor reconstructs
`0.03458331945217734` (10.375 times the requested variance). Actual pinned
QuantLib `pseudoSqrt(NoAlgorithm)` on **the same covariance matrix** instead
reconstructs `0.0033333194521773454`. This is not Monte Carlo sampling noise.
Small numerically positive pivots amplify cancellation in the subsequent
low-rank columns. The arithmetic path's native coordinate ordering is important
for existing verified ORE cases, but matching the algorithm alone does not
establish covariance fidelity in such regimes.

The exact reproducible input is in `_exact_factors()` in the audit script.
In a deterministic 3,000-transition sweep of nine-factor models with rank
1–3 instantaneous correlation, rate vol from 0 to 3%, FX vol from 0 to 20%,
mean reversion from 0 to 5%, and daily/monthly/annual intervals, the relative
metric is `max(abs(LL' - Q)) / max(abs(Q))`; tolerance `1e-12`.

| Correlation diagonal perturbation | Cases | INGOT relative failures >1e-12 | Pinned QL also fails/rejects among these | Maximum INGOT error |
| ---: | ---: | ---: | ---: | ---: |
| 0 (exact low-rank) | 600 | 39 | 34 | 5.7844 |
| 1e-14 | 600 | 10 | 10 | 1.5785e-7 |
| 1e-10 | 600 | 0 | 0 | 6.1023e-15 |
| 1e-6 | 600 | 0 | 0 | 9.3992e-16 |
| 1e-3 | 600 | 0 | 0 | 9.4273e-16 |

Six exact-rank cases have errors greater than `1e-8`; one `1e-14` case also
does. These are deliberately adversarial rather than an empirical frequency
estimate. Ordinary correlations and the near-singular controls (`>=1e-10`
diagonal perturbation) pass this sweep. Perfect correlations and vanishing
vols are not representative market calibrations, but are legitimate supported
stress inputs and should never fabricate risk.

A native-only direct fallback is not sufficient: in a separate exact-rank
case, at one year QL itself reconstructs a matrix with `12.92` relative error
while INGOT happens to reconstruct it correctly; at five and 20 years QL
`pseudoSqrt` rejects tiny negative eigenvalues rather than returning a factor.
The native comparison is to the pinned QuantLib factorization exposed by the
Python package, using INGOT's already-calculated covariance, **not** a fresh
ORE XML end-to-end simulation.

**Suggested parity-aware remedy:** verify the flexible factor whenever it is
constructed, with scale-relative reconstruction tolerance and a small
machine-roundoff floor for near-zero rows. Leave the existing passed native
ordered arithmetic unchanged. If the factor fails, try pinned QuantLib's
actual `pseudoSqrt(NoAlgorithm)` on the identical matrix and accept only if
its reconstruction passes; both use the same ordered coordinate convention.
If it also fails, reject with a clear, source-specific singular covariance
error rather than silently simulating a different model. Spectral rotation,
pivot-order changes or diagonal jitter would change Sobol path identity and
must not be substituted inside the claimed native route. An explicitly
labelled alternative stable factorization can be considered separately if
economic-only (rather than native path) parity is required. Add exact
monthly reproducer, preserved existing ordinary path hashes, and explicit
fallback/rejection regressions before merging.

## P2: Bachelier deep OTM cancellation

With strike -2%, normal standard deviation 10bp, an eight-sigma OTM floorlet
returns `-2.7679943466385835e-19` in rate units; QuantLib's positive value is
`7.550262411941576e-20`. An 8.3-sigma OTM caplet also becomes negative.
At 10 sigma the values are inflated by roughly 103 times. Both an independent
`erfc` tail formula and QuantLib agree on the tiny positive values; the
current `erf` CDF and `1-CDF` subtract near-equal floating-point values.

The monetary error is negligible on ordinary portfolios (about `3.5e-10`
currency units even for a 1bn notional and unit accrual in the first example),
but negative long-option values violate the payoff bound. Use a stable tail
CDF (`erfc` or normal survival), evaluate OTM sides without subtracting from
one, and retain explicit zero-vol intrinsic and parity limits. Do not introduce
blanket payoff clipping as a substitute for testing the correct tail value.
Re-run the independent optionlet tail gate and existing cap/floor parity tests.
