# Local architecture wave integration, 10 December 2026

This candidate starts from PR27's reviewed base
`0fd2d3fb8175569824c2342aa738767d96a057ed`. It integrates the staged API tip
`9bb8b3c04806ce7d24e205b1314a8071e28e9f38`, XML publication route
`c7f04065ad8598f3d18f3a3c1132bc9f97a2aa1f`, role-bound curve regression
`81322a050d3b418a5f099032dac3da603b119fc6`, and overnight cap/floor source
binding `17fea51da92163a540ba8fe230bcfb8252284551`. It also includes classic
CVA runtime optimization `6935c3a8e782f8110b67ba7f718bb4f39ba37cce` and BFRR
source support `407e20347eede39d52c7918c091c7dc65ac85261` plus
`d3febd3b8d2c0216ea508489eef1508a7d082916`.

The staged API adds caller-supplied European equity option states and uses the
product capability for option values and log-spot delta. It does not add a new
control-variate estimator: `run(ExposureRequest)` keeps its existing IID and
importance-sampling behavior. Ordinary native Sobol path identity remains
covered by the existing regression tests. XML publication planning is shared
through the prepared route. The overnight cap/floor path now validates its
selected raw projection curve, surface, valuation date, and required historical
overnight fixings before marking.

The staged API module was split into a small façade and exposure implementation;
the sampling kernel now invokes the shared swap product capability directly.
This removes a runtime import cycle without changing the mark operation.

## Verification

Focused checks ran with Python 3.12, QuantLib 1.44, and the staged source corpus
at `/tmp/ingot-ci-staged-v2-1208`:

- Before the CVA and BFRR additions, 90 staged API, product capability, XML
  report, DiscountRatio, source-bound exposure, ON cap/floor, and architecture
  tests passed.
- After all additions and the swap-term module split, 79 focused tests passed
  across BFRR quote/fixing/helper paths, staged API, CVA repricing, swap paths,
  cross-currency marks, and the architecture gate. One optional Torch test
  skipped because Torch is not installed.
- The architecture scan reports zero current, new, or stale findings.
- The raw DiscountRatio CLI test is included in the first unit run. No full
  unit suite was run in this integration pass.
- The CVA lane's existing receipt records a successful candidate CLI against
  native ORE (46.87s versus 34.20s) and unchanged base CVA. Its bounded FX
  volatility residual is €0.1611; see
  [the receipt](benchmark-results/classic-cva-runtime-1210.json). This
  integration did not repeat that native comparison.
- Sol's subsequent independent GO reports candidate CLI 45.53s versus native
  ORE 38.34s, matching output keys, and a maximum FX volatility residual of
  €0.1608. Those native results were provided by the review handoff and were
  not rerun in this integration.
- The BFRR lane's existing receipt reports 30 quarterly overnight tenor-basis
  pillars repriced with maximum error `1.29e-13` and maximum native discount
  factor difference `5.93e-7`; its focused lane run was 14 passed, 7 skipped.
- Final portable CI-style run used four two-worker shards: all 3,947 collected
  test nodes ran exactly once, with 3,789 passed and 158 skipped; no failures.
  The aggregate validation reports a 194.768s critical path and keeps native
  oracle execution disabled.

## Sol review fixes

The follow-up review hardening corrects long-put log-spot delta sign and makes
equity delta enforce the same valuation-date and currency identity as value.
Swap state delta now uses the re-prepared plan retained by caller-selected
observation grids. CLI completeness requires every requested artifact within
an analytic to complete, including the `xvaSensitivity` alias of `xva`.
Staged collateral checks a SHA-256 fingerprint of the exact signed valuation
payment ledger before accepting accumulated gaps, so a same-identity doubled
ledger cannot alter closeout amounts.

The composite quote duplicate regression now follows pinned native ORE's
first-row-wins behavior. This is grounded in Engine commit
`bf423b2bfe863914618ff8062a28c58038a0d0ab`: `OREData/ored/marketdata/csvloader.cpp`
inserts each market datum into a set keyed by `MarketDatum::operator<`, and
`marketdatum.cpp` compares as-of date then quote name. The later duplicate is
therefore not inserted, even when its numeric value conflicts. The test checks
the retained first value and unchanged curve pillars/nodes, while missing
selected quotes still fail closed.

## Limits

The staged API remains the bounded product valuation and supplied-state risk
slice documented in [staged-api.md](staged-api.md). It does not change the
existing exposure estimator. The overnight cap/floor changes have source-state
and fixing-selection unit coverage, but this candidate has no fresh native ORE
raw-state reconciliation receipt for that ON path. The BFRR ordinary
EUR-in-USD FX option path still fails closed on an unresolved role dependency;
no option parity is claimed. Existing nominal path parity is regression-
covered; no additional native run is claimed here.
