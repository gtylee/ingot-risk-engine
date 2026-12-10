# ORE parity wave integration checkpoint

Source checkpoint: `2c358dd034e6dfa19542c4cdea17946c7268aa57` (10 December 2026).
This local integration candidate starts from approved `main` at
`9b606ea8fe8a026a1905e179ab8e516c8bf274a2`. It combines the ordinary XML,
FX settlement, fixed/float TRY CCS, swaption smile, Bermudan historical
exercise, compounded overnight Bermudan, and cap/floor scenario-mark lanes.
The duplicated ordinary report patch was included once. MPOR and CVA lanes
remain outside this integration.

## Evidence run on the candidate

- Focused lane and architecture checks: 172 passed.
- Fresh pinned-native overnight Bermudan raw-cube comparison:
  `tests/integration/test_native_overnight_bermudan_exposure.py` passed.
- Fresh pinned-native historical exercise lifecycle comparison:
  `tests/integration/test_bermudan_historical_exercise_native.py` passed.
- The CCS public-route native comparisons and quote/coupon mutations are
  recorded in [fixedfloatccs-native-evidence.md](fixedfloatccs-native-evidence.md).
- The matched SensiSmile rows and unresolved BFRR raw-market dependency path are recorded in
  [market-risk-swaption-native-reconciliation.md](market-risk-swaption-native-reconciliation.md).
- Historical exercise and full physical Bermudan valuation boundaries are
  recorded in [bermudan-historical-exercise-native.md](bermudan-historical-exercise-native.md)
  and [bermudan-swaption.md](bermudan-swaption.md).

## Remaining scope gaps

The pending MPOR/CVA lanes are not included. At integration of those commits,
update the [current capability matrix](current-status.md), the MPOR convention
and evidence notes ([MPOR CLI](ore-mpor-cli.md),
[source diagnostics](ore-mpor-cva-diagnostic.md)), and the
[active CVA sensitivity contract](active-cva-sensitivity.md) from their exact
new native receipts. Keep gap-flow mode, collateral currency, allocation,
scenario identity and sensitivity recalibration boundaries explicit. Do not
infer parity from a portable test pass.

- **FX BFRR source pricing:** the public source-smile parser retains ORE's
  first duplicate quote with provenance, but the ordinary BFRR option's
  candidate NPV is still unverified. Selected source construction still lacks
  the needed `IborFallback`, `FX Forward`, and special overnight deposit curve
  recipes. No native parity claim is made for this product route.
- **Overnight cap/floor raw state:** compounded ON cap/floor scenario marking
  has focused unit coverage, but this wave does not establish fresh native
  rawcube parity for those cap/floor marks. Keep raw-state acceptance open.
- **Historical physical exercise:** the fresh native check verifies recorded
  settlement cashflows and lifecycle replay. It does not establish general
  cross-engine physical Bermudan NPV/cashflow parity or add pending-premium
  treatment.
- **Integration gate follow-up:** the old opt-in
  `test_original_ccs_cli_matches_fresh_native_pathwise_outputs` assertion
  expects exit 255 for supplemental gaps. The current core-complete
  dispatcher returned 0 in a fresh eight-path CCS source probe, with an
  incomplete overall manifest. Update the historical test's status
  expectation and inspect artifact coverage, without relaxing any economic
  tolerance. Audit analogous opt-in partial-output assertions.
- **Other bounded behavior:** each source adapter remains limited to its
  documented product, market-role, exercise, simulation, and analytic scope;
  unsupported source combinations continue to fail closed. This candidate did
  not run the full repository suite.
