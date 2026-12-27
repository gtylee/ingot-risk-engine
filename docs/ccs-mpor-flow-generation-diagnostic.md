# Source-generated CCS MPOR cashflows: one native differential

This is a diagnostic, not a producer dispatch or a claim of broader native
calibration/price parity. The comparison reconstructs source-defined
coupon/principal path amounts on the unpaired ActualDate valuation grid and
only then opens the native cube. The witness has one EUR-funded IRS hedge, one
fixed-principal CCS and one resetting CCS, a single EUR cash CSA using
Symmetric 2W, and four paths through 242 monthly dates from as-of 2016-02-05.
There is no explicit simulation CloseOutLag, no paired closeout cube and no
option exercise. Native ORE compiled at
`bf423b2bfe863914618ff8062a28c58038a0d0ab` wrote the three-depth FloatNPVCube
with simulation/storeFlows=Y.

For each future date except the terminal valuation date, **the flow window is
(valuation date, next valuation date]**, not the CSA's calendar-day lag. The
native calculator calls live cashflow amounts in the market as of that
valuation date, with actual or backfilled fixings when available and forecasts
otherwise. It aggregates signed local amounts by **actual native leg** before
separating signs, converts using the valuation-date FX, and divides by that
date's numeraire once. No discount bond is applied. Principal exchange legs
are appended separately from the original coupon legs, but multiple reset
exchange events on the same principal leg net before the sign split. A model
that combines coupon and principal into one compiled leg had 34 differing
float32 cells, even though the net flow was nearly unchanged. Final storage is
depth 1 positive and depth 2 negative; t0 is not an additional flow window.

The three-trade native witness contains 5,808 signed cells; the independently
generated depths match all of them exactly in float32, including 101 positive
and 95 negative nonzero cells. The case includes a real endpoint event:
Funding-NonReset matures on 2020-02-05, and the flows on that valuation date
are captured by the previous 2020-01-06 row, not by 2020-02-05. The script
also reports default mark residuals separately, without treating them as gap
flow errors; the 2,904 future default PV cells were exact in this witness. No new path dates, pricing rules or logging changes are added.

Reproduction (an isolated candidate XML may add an explicit EUR NPV analytic
to the unchanged producer input tree to satisfy the existing market binder;
it does not change configured paths or payments):

```sh
PYTHONPATH=src python scripts/check_ccs_mpor_flow_generation.py \
  /path/to/candidate/Input/pilot.xml /path/to/native/Output/cube.csv.gz

INGOT_MPOR_FLOW_GENERATION_SOURCE=/path/to/candidate/Input/pilot.xml \
INGOT_MPOR_FLOW_GENERATION_ORACLE=/path/to/native/Output/cube.csv.gz \
  python -m pytest -q tests/integration/test_ccs_mpor_flow_generation_diagnostic.py
```

Witness native cube SHA-256:
`6a24443f501353666964984761130b4cb47794510dc894431c7e9fa76b5acaf2`.
Native aggregation scenario SHA-256:
`2c7d8cbe842d7b4aa4f7164bc09b260dd3ecfd82df854d9b997dbbf98e1dcb7b`.
The differential prints the bound raw source hashes for an independent receipt.

## Typed producer transport

`stream_ccs_mpor_producer_artifacts(assembly, run)` reuses the source-bound
BothPay CCS XVA run's existing market and default PV cube. No calibration,
scenario generation, or default PV pricing is repeated. Signed flows are
immutable float32 values bound to the exact trade, path and date identity
before serializing the same native depth-three format used by the saved
consumer. The associated scenario transport comes from that same market.
The source must explicitly request `simulation/storeFlows=Y`. The producer
seam is restricted to the witnessed daily EUR-style same-currency bilateral
cash CSA terms (one Symmetric 2W agreement, zero thresholds, MTA, IA and
spreads), a regular unpaired ActualDate grid, and no funding or alternative
stored depths. The materialized serializer is capped at one million signed
cells.

The opt-in test serializes both generated transports and reads them back:
native t0 and all 8,712 future NPV/flow cells are exact after axis alignment;
the five scenario key series agree to absolute `1e-9`. On the witness, the
generated cube hash is
`a450c07899d20973588cdee78e603567945d018b92a7b7613b65480a19cc196f`
and the generated aggregation scenario hash is
`50eeab6070afff9ea582d41879f1af307e6923b476d6af0f642677e5294e77a2`.
These are generated transport hashes, not claims of native serialization byte
parity or end-to-end ordinary CLI report parity.

Normal ORE XML dispatch is deliberately unchanged. Its serializer refuses a
`storeFlows=Y` request without a bound generated artifact rather than writing
a mislabeled depth-one transport. Widening ordinary CCS dispatch needs to own
the selected mode in XVA aggregation as well as raw/net reports, companion
coverage and the artifact-completion receipt. The producer seam publishes no
reports or files on its own.
