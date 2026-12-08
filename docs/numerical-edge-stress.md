# Bounded numerical edge stress

Baseline: `5dbffe66170efa75c1b4b5455bdfb500b280a613`. This is a numerical
stress lane, not a MarketRisk or complete native ORE gate. Existing raw fixture
contracts, configured paths, deterministic references and independent analytical
moment calculations are retained. The initial audit made no valuation code
changes; the ordered-covariance remediation below preserves existing valid
native coordinates and prevents invalid factors from entering the simulator.

## Reproduce

```sh
PYTHONPATH=src python -m pytest -q tests/unit/test_numerical_edge_stress.py
PYTHONPATH=src python scripts/validate_numerical_edges.py --sweep --output numerical-edge-receipt.json
```

The original ordinary unit module contains 112 passing tests, plus nine
ordered-factor regression tests in
`tests/unit/simulation/test_ordered_covariance_guard.py`. The separate audit
exits 1 for a numerical failure; the singular covariance audit distinguishes
expected fail-closed rejections from bad or unexpectedly rejected factors.

## Results

| Case | Evidence | Result |
| --- | --- | --- |
| Negative discount/forward curves and historical fixings | Copy the raw `scenario_eur_swap` fixture; replace four direct zero quotes, four deposit/FRA/swap projection quotes, and two fixings with negative values. All four bootstrap residuals <3e-15. Ordinary and seven-path zero-alpha PV match independently summed signed cashflow DCF within `2e-7` currency units. | Pass, raw input variant |
| Short/long floating coupon stubs under negative rates | Two variants of one source coupon retain original named-index value/maturity, change coupon accrual end by -75/+55 days, and delay payment by seven days. Both match analytic signed DCF within `2e-8`. | Pass, kernel-only |
| Negative strikes/rates with zero/near-zero normal vol | 15 normal physical European swaption cases from rates -3%, -1.5%, near zero and vol `[0, 1e-14, 1e-8, .001, .01]`; payer/receiver parity and QuantLib formula comparison. Four normal optionlet intrinsic/ATM cases. | Pass in tested region |
| Covariance under singular/near-singular 3-factor rates/FX | 90 cases (zero or tiny rate/FX vol, high or signed-singular correlations, one-day to 20y intervals), analytic degree-two independent quadrature at zero kappa; ordered factor reconstruction. | Pass |
| No volatility and negative-rate FX carry | 17 paths, two currencies, exact rank-one correlation, all zero vol. Every path follows deterministic carry; inconsistent/non-PSD model correlation rejected. | Pass |
| Near-offset net and global PFE | 17 paths, ±100m original double marks; independent scalar expected raw and individually rounded native float32 profiles, all four quantile levels. A 1-unit residual deliberately disappears at native storage precision. | Pass; rounding is native behavior |
| Nine-factor ordered covariance factor | Original failure and validated fallback/rejection below. | **P1 remediated**; no fabricated risk |
| Deep OTM Bachelier unit payoff | Positive independent integral; all 20 audit points pass through 37 sigma, max relative error 8.83e-13. | **Pass (P2 resolved)** |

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

**Implemented parity-aware remedy:** each flexible factor must reconstruct
its input. With `scale = max(abs(Q))`, the normalized error per `(i,j)` is
bounded by `1e-12 * sqrt(max(Qii,0)/scale) * sqrt(max(Qjj,0)/scale) + 64 eps`.
This checks small marginal variances without introducing an absolute
volatility cutoff. A valid original factor is returned unchanged, preserving
its ordered coordinates. Otherwise try pinned QuantLib's actual
`pseudoSqrt(NoAlgorithm)` on the identical matrix and accept only a verified
lower-triangular result. If that fails or does not reconstruct, report an
explicit singular/ill-conditioned covariance error before returning any paths.
No diagonal jitter, covariance repair, pivot-order change or spectral rotation.

The original signed-rank-one monthly failure now reconstructs GBP/CHF
variance `0.0033333194521773454` through the actual native ordered fallback.
The longer irreducible five/20-year cases explicitly reject, and the valid
one-year original factor remains unchanged rather than unconditionally
substituting the broken native factor. The full pre/post sweep confirms:

| Correlation diagonal perturbation | Original factor preserved | Verified native fallback | Explicit irreducible rejection | Bad returned factors |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 539 | 7 | 54 | 0 |
| 1e-14 | 582 | 0 | 18 | 0 |
| 1e-10 | 600 | 0 | 0 | 0 |
| 1e-6 | 600 | 0 | 0 | 0 |
| 1e-3 | 600 | 0 | 0 | 0 |
| **Total** | **2,921** | **7** | **72** | **0** |

The stricter marginal-aware guard appropriately rejects some inputs that
passed the old global-only `1e-12` check. Every rejected case in this sweep
failed both ordered reconstruction paths; there were no unexpected rejections
or changes to a previously valid factor's coordinates. In all 1,800 controls
with diagonal perturbation at least `1e-10`, original ordered factors remain
bitwise unchanged. Accepted factors have maximum global relative residual
below `8.9e-13`. Nine dedicated tests verify actual monthly path generation,
near-singular controls, zero-vol factors, marginal-aware error detection and
fallback failure/indefinite-input rejection. The focused combined suite
(141 tests) also preserves the existing pinned ORE exact stream receipts.
The deliberately degenerate rows are diagnostic, rather than a new native
end-to-end source-acceptance claim.

## P2: Bachelier deep OTM cancellation — resolved

Before the fix, with strike -2% and normal standard deviation 10bp, an
eight-sigma OTM floorlet returned `-2.7679943466385835e-19` in rate units;
the correct positive value is about `7.55026241194e-20`. An 8.3-sigma OTM
caplet also became negative. At ten sigma the values were inflated by
roughly 103 times. The cancellation came from the rounded `erf` CDF and
`1-CDF`, not from a negative mathematical option price. The ordinary cash
error is tiny, but it violates the long-option payoff bound.

The common normal unit pricing kernel now calculates the same time value
for both option directions, then adds the appropriate signed intrinsic.
Write `x = |F-K|/s` for positive standard deviation `s`. For moderate
moneyness, the OTM premium is
`s * (phi(x) - x*erfc(x/sqrt(2))/2)`. The survival function does not
subtract a near-unit CDF from one. For `x >= 12`, the equivalent positive
integral is

```
s * phi(x)/x^2 * integral_0^infinity y exp(-y - y^2/(2*x^2)) dy.
```

The normalized integral is evaluated in a 16-term polynomial in
`1/x^2`, from the alternating Taylor expansion of the second exponential.
The integrated remainder is bounded by `33!!/x^32 <= 1.86e-16` at
`x >= 12`; the remaining density and scale combine in log space before
exponentiation, avoiding premature density underflow. This is not a clamp.
Only representable numerical underflow can produce an OTM zero. Exact zero
volatility gives intrinsic; arbitrarily small positive volatility at the
money retains the normal time value.

The resolved capfloor kernel, scalar normal swaption calibration and
independent raw-source capfloor valuation share this formula. A separate
96-node Gauss-Legendre quadrature integrates the positive expression on
`[0,64]`; the discarded tail is less than `1.1e-26` in normalized
integral units. The audit covers both sides from five to 37 sigmas:
all 20 cases pass, maximum relative error `8.83e-13`, including the
previously negative values. The vector/scalar tests also cover the
12-sigma numerical transition, negative rates, put-call parity, exact zero
and positive tiny volatility, and a scaled example with an underflowing
density but representable premium. Existing core normal-option pricing and
LGM calibration tests pass; this is a numerical edge proof, not a new
full native portfolio parity gate.
