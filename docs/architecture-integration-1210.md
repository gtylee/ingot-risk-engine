# Local architecture wave integration, 10 December 2026

This candidate starts from PR27's reviewed base
`0fd2d3fb8175569824c2342aa738767d96a057ed`. It integrates the staged API tip
`9bb8b3c04806ce7d24e205b1314a8071e28e9f38`, XML publication route
`c7f04065ad8598f3d18f3a3c1132bc9f97a2aa1f`, role-bound curve regression
`81322a050d3b418a5f099032dac3da603b119fc6`, and overnight cap/floor source
binding `17fea51da92163a540ba8fe230bcfb8252284551`.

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

- 90 unit tests passed across staged API, product capabilities, XML report and
  DiscountRatio entrypoints, source-bound exposure model paths, ON cap/floor
  source routing, and the architecture gate tests.
- The architecture scan reports zero current, new, or stale findings.
- The raw DiscountRatio CLI test is included in that unit run. No full unit
  suite or new expensive native ORE comparison was run in this integration
  pass.

## Limits

The staged API remains the bounded product valuation and supplied-state risk
slice documented in [staged-api.md](staged-api.md). It does not change the
existing exposure estimator. The overnight cap/floor changes have source-state
and fixing-selection unit coverage, but this candidate has no fresh native ORE
raw-state reconciliation receipt for that ON path. FX BFRR and classic runtime
active lanes are intentionally not part of this wave. Existing nominal path
parity is regression-covered; no new native run is claimed here.
