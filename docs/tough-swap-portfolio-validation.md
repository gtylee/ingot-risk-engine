# Larger novel mixed swap portfolio: independent ORE evidence

This is a deliberately harder raw-input check, not a replay of the native
example portfolios or a blanket XVA acceptance. The fixture generator in
`tests/integration/novel_multicurrency/tough_cases.py` creates new economic
terms using the pinned ORE market, fixing, curve, calibration, pricing engine
and convention data (Engine revision
`bf423b2bfe863914618ff8062a28c58038a0d0ab`). The native oracle is separate
from INGOT and is run **after** INGOT; both receive identical fresh raw input
trees. The integration test asserts raw-file hashes before and after execution.

The new book contains **15 trades in four currencies**, six funding CCS and
nine local fixed/Ibor swaps, including near-offset pay/receive pairs in each
of EUR, GBP and CHF. Reporting currency EUR, approximately EUR167.03m sum of
reported first-leg notionals, 3–11-year maturities, forward and spot starts,
varying directions, contractual basis spreads and notional sizes. It uses the
source five-currency (EUR/USD/GBP/CHF/JPY) calibrated model, 242 exact monthly
future dates, Sobol Brownian bridge, 256 paths, seed 617. The base test is
unsecured (inactive CSA, zero MPOR), with CVA and trade/netting EPE, ENE, PFE
and Basel reports enabled. DVA and funding/other adjustments are **not
requested**; their zero report values are not evidence for DVA.

## Fresh native comparisons

Recorded independently on INGOT source `8a8e440e69c1353a5010f51c544c29291a045274`
(single reset) and `6f58456e70c8d4b81beec571e5705abdf01b9f67`
(shared FX reset fixing correction, both distinct reset principals).
Native executable SHA-256
`ae65e8687006bb1e08ceaeaf13d8f925e9a4f4f92b23b5a0a0951574bc7cf8d6`.

| Quantity | One reset | Two distinct reset notionals |
|---|---:|---:|
| Requested analytic completeness | Complete | Complete |
| Trades / keyed cashflows | 15 / 444 | 15 / 454 |
| Maximum NPV error (local or EUR) | 0.000002 | 0.000002 |
| Maximum local PV error | <0.0000008 | <0.0000008 |
| Net CVA (EUR), native and INGOT | 81,163.64 | 86,249.24 |
| Sum of standalone trade CVA (EUR) | 240,987.77 | 234,730.77 |
| CVA reduction from netting | 66.32% | 63.26% |
| Deflated gross vs net 12th-month EPE (EUR) | 5,749,079.50 / 798,454.08 | 5,397,186.92 / 1,126,009.36 |
| Complete raw cube keys | 929,295 | 929,295 |
| Complete net cube keys | 61,953 | 61,953 |
| Raw cube MAE (EUR) | 0.000004100 | 0.000004146 |
| Net cube MAE (EUR) | 0.000009213 | 0.000013204 |
| Max raw / net absolute error (EUR) | 0.50 / 0.50 | 0.50 / 0.50 |
| CLI wall time (INGOT / ORE, s; preliminary concurrent workloads) | 29.22 / 12.90 | 29.43 / 13.39 |

Both XVA CSVs are byte-identical with 16 rows (15 standalone trades plus
one netting set). All 16 exposure profiles have 243 matching dates, values
within one integer EUR for trade exposure and one cent for net exposure.
The largest observed cube difference is one float32 unit (a 0.50 EUR
difference at a raw value near -4.77m EUR and net value near -7.82m EUR).
The tests bound each raw mark by its native float32 unit plus CSV rounding;
net errors also account for the measured constituent errors before net storage
rounding. Comparison is by trade/date/sample/depth, not row order.

The remaining known deterministic report-field difference is
`fixingValue` on some FX-linked reset coupons. ORE's
`cashflowutils.cpp` uses the full index fixing forecast for the wrapped
floating coupon, while the effective at-par coupon's rate minus spread is
reported by current INGOT. Four (one reset) or six (two reset) rows differ
by up to 5.858e-7 in rate (0.005858 bp), despite matching Coupon/Amount
and sub-micro-unit PV. Tests distinguish this specific diagnostic from
economic amounts and forbid discrepancies elsewhere beyond documented
serialization precision. One cashflow amount differs by one 4-decimal CSV
unit (0.0001).

## What the harder book found

* Before the shared-fixing correction, native ORE priced the two-reset book
  successfully, but INGOT blocked XVA with
  `one CCS FX fixing cannot bind different reset notionals`. The book has
  USD17.3m and USD8.7m reset principals on the same EUR/USD fixing date.
  The correction binds one oriented rate to the common source FX
  index/fixing date; each contract retains its own reset principal and payer
  sign. A focused two-contract test verifies a 2.5x independently scaled
  reverse payer coupon and principal, identical first-trade marks, and
  fail-closed conflicting quote orientations.
* The **three-netting-set** variant (five trades per counterparty) is a valid
  native book. Native A net/standalone-sum CVA EUR40,255.58/91,784.11; B
  EUR8,659.48/54,109.93; C zero/zero with its selected credit source. The
  candidate correctly computes all 15 deterministic NPVs and 444 cashflows,
  publishes that partial scope, exits 255 and does not emit simulation/XVA
  cubes/reports because the mixed CCS route currently requires one netting
  set and counterparty. The tests assert this exact blocker and never
  interpret native-only CVA as an INGOT result.
* The **other CCS currency pairs** variant includes EUR/GBP and EUR/CHF
  funding contracts (GBP coupon fixing lag follows the named GBP-LIBOR
  index). A valid native full XVA run prices all 15 trades, but the current
  deterministic CCS route explicitly supports only EUR/USD pairs and
  rejects the request without claiming NPV or XVA completion. An initial
  exploratory variant with an explicit nonstandard GBP two-day coupon lag
  was also accepted by native and rejected by INGOT's named-index fixing
  lag gate; this was a separate scope limitation.

The untouched original ORE Exposure CCS 1,000-path, 3-trade entrypoint
was rerun separately before and after the shared-fixing correction. On the
corrected source, the native XVA CSV is byte-identical (CVA EUR210,959.66).
All seven INGOT payloads (NPV, cashflows, cube, aggregation scenario data,
raw cube, net cube, XVA) are unchanged from the prior candidate. Unrelated
curve and market-calibration companion reports remain partial, so the
original entrypoint correctly retains its incomplete overall status.
This is not a claim of broad multi-netting, arbitrary CCS cross-pair,
active CSA/MPOR, DVA/FVA, sensitivities or additional-product XVA parity.

## Reproduce

Run the four opt-in tests against the separate pinned executable locally:

```bash
INGOT_NATIVE_ORACLE=1 INGOT_ORE_EXECUTABLE=/path/to/pinned/ORE \
  INGOT_PINNED_ENGINE_SOURCE=/path/to/Engine PYTHONPATH=src \
  python -m pytest -o addopts='' -q -s \
  tests/integration/novel_multicurrency/test_tough_swap_book.py
```

Archive native source inputs at the pinned SHA, never copy native outputs
into the candidate run. No large output cubes are stored in the repository.

The four opt-in integration cases completed in 158.37 seconds on the local
verification run (two actual complete matched books, two explicit native-valid
scope exclusions), plus 17 focused core tests. The test-only commit does not
change production valuation or report code.
