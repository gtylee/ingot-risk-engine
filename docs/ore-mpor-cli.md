# Original Symmetric MPOR CLI report scope

The original collateral producer and consumer now use the same transactional
report dispatcher as the other source entry points. Start from the unmodified
raw fixture (no native output files):

```sh
tmp=$(mktemp -d)
cp -R tests/fixtures/ore_mpor_predecessor/Examples "$tmp/"
ingot "$tmp/Examples/ExposureWithCollateral/Input/ore.xml"
ingot "$tmp/Examples/ExposureWithCollateral/Input/ore_mpor.xml"
```

Supported predecessor and consumer invocations return status 0 when their
requested core analytics complete. Their manifests still mark the overall
request incomplete when requested curve/calibration companions are unavailable.
The receipt distinguishes those supplemental artifacts from completed
predecessor, simulation and Symmetric XVA reports.

The producer owns its cube and scenario data independently of consumer count.
Several consumer XML files may reference the same producer output. The
producer validates the selected producer and consumer XML/conventions before
building; consumer XML and CSA hashes are excluded from producer cube
lineage. Each consumer separately validates its own supported coupon policy
and CSA against the producer's committed artifacts and regenerated source
identity. Consumer source binding therefore does not make producer artifact
identity depend on future consumers. The explicit
`exerciseNextBreak=Y` consumer remains unsupported. The producer publishes a
depth-three float32 NPV/positive-flow/negative-flow cube and the configured
aggregation scenario data. The stored flows cover payments in the interval
(current simulation date, next date], using the coupon, currency conversion
and numeraire at the current date; each leg is netted before the
positive/negative split. T0 and terminal future-flow depths are zero.

The original `ore_threshold.xml` consumer also runs against the same producer
generation and applies its own threshold CSA and requested funding and
collateral adjustments. `ore_threshold_break.xml` is rejected because its
`exerciseNextBreak=Y` policy is outside this predecessor slice.

The consumer requires a committed INGOT generation receipt from the producer.
It checks the receipt identity, source and consumer XML hashes, artifact
ownership and actual artifact digests. It independently regenerates the
selected source model and compares both numerical lineage and serialized
predecessor hashes, then rechecks the producer generation. Arbitrary native,
unowned, edited or stale outputs cannot satisfy this requirement; no external
oracle outputs are read for pricing. The consumer runs the actual settled
collateral ledger, not a replay of native output values.

For the selected source static credit, Marginal allocation and Symmetric
CSA contract, reports include ordinary NPV/cashflows, net and trade EPE/ENE/PFE,
Basel measures, signed marginal EPE/ENE, CVA and DVA, named funding adjustments
(including the own/all survival exclusions), COLVA/CollateralFloor and signed
allocated CVA/DVA. Inactive CVA sensitivity has its native header-only report.
MVA, KVA, dynamic credit, standalone active `cvaSensi`, other allocation
methods and other MPOR modes are not implied by this scope; unsupported active
requests fail rather than fabricating adjustments. The separately integrated
classic `xvaSensitivity` scenario adapter is documented in
[active CVA sensitivity](active-cva-sensitivity.md).

## Independent numerical comparison

A separate fresh pinned native ORE run used precisely the twelve original raw
files as recorded in [the MPOR diagnostic](ore-mpor-cva-diagnostic.md).
The unchanged producer and consumer CLI invocations on an independent raw-only
copy each generated their own reports. All 3 NPV rows match native
byte-for-byte; all 172 ordinary cashflow rows have numerical differences below
(5.1\times10^{-9}\) currency units. The producer's complete 4-row XVA CSV is
byte-identical to native.

The active consumer's netting CVA is 14,631.75, DVA 24,385.14, FBA
11,638.10, FCA -2,299.58 and Basel EPE/EEPE 476,560.00/1,201,477.63: all match
native at reporting precision. All named funding fields, trade CVA/DVA,
Basel and allocated DVA columns match. Allocated CVA differs by at most 0.01,
and CollateralFloor by 0.12 (INGOT -248,340.56 vs native -248,340.44).

On 1,740,000 future stored-flow depth coordinates, the maximum absolute
difference is 0.0625 and RMSE 0.000152 (five small values exceed one
native float32 ULP plus 0.000051, maximum such residual 0.0001045).
Netting exposure has 291 rows, matching dates/times and Basel columns to
0.01. Active netting EPE/ENE/PFE/expected collateral differ at most
0.02/0.12/0.50/0.11. Three trade profiles have matching dates and schema,
ordinary reported EPE/ENE/PFE differences at most 1 (integer precision).
At one date, marginal EPE ratios amplify rounding/collateral residuals to
37/25/13 on approximately 775,700/-478,900/-130,800 of signed allocations.
This does not alter the economic XVA conclusion.

The pinned native loader defect described in the diagnostic omits the first
scenario data row on reload; the resulting first-date/sample collateral
outlier accounts for the material CollateralFloor residual. INGOT does not
replicate that defect. These are numerical comparisons for this named source
contract, not claims of full native byte parity or full MPOR gate completion.

### One-quote sensitivity confirmation

As a correction to the single-point collateral comparison above, the same
selected-source workflow was also checked after a +1 bp move to the 5Y EUR
swap quote `IR_SWAP/RATE/EUR/2D/1D/5Y` (from -0.001745 to -0.001645). Native
and INGOT each changed CVA by -1.08 and DVA by -1.78 at report precision;
the bump changes matched exactly. The other reported XVA levels also matched
at report precision. Across 4,350 selected depth-zero marks, 3,952 changed
above 1e-4, there were no sign mismatches, and the largest native/INGOT
difference in the mark-change vector was 0.25. Mean inferred collateral
balances were checked against `ExpectedCollateral` at all 290 profile dates;
the largest absolute mean residual was below 0.007 currency units for both
engines. These balances are inferred from the cube and net marks; this check
does not establish event-by-event margin-call or settlement-ledger parity.
The machine-readable comparison used for this scoped check is
`/tmp/ingot-collateral-quote-bump-1211-summary.json` (SHA-256
`c3d9b02369f4fb24690f19e231f97961d1e03e2ba0cc725c863e1c8c312f6c0a`).
