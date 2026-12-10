# ORE parity wave integration checkpoint

Source checkpoint: `049629da359ae81a94eb08a2c45c82f5aaef7a2d` (10 December 2026).
This local integration candidate starts from approved `main` at
`9b606ea8fe8a026a1905e179ab8e516c8bf274a2`. It combines the ordinary XML,
FX settlement, fixed/float TRY CCS, swaption smile, Bermudan historical
exercise, compounded overnight Bermudan, and cap/floor scenario-mark lanes.
The duplicated ordinary report patch was included once. MPOR and CVA lanes
remain outside this integration.

## FX fixing follow-up

The FX settlement lane was independently reviewed and its P1 fixes are in
`318614c1ae5842b6e335d71231f2a4d68f8a6ba0`; the subsequent evaluation follow-up
is `049629da359ae81a94eb08a2c45c82f5aaef7a2d`. Cash FX NPV now keeps future
forwards in contractual bought-to-sold quote orientation, reads sourced past
and as-of fixings when `implyTodaysFixings=N`, and projects as-of rates when
the setting is `Y`. Lifecycle replay normalizes inverse fixing pairs and
rejects missing, nonpositive, or unrelated-pair fixings. ORE's default
`Dimension=Smile` path is rejected until raw BFRR source support is available;
it is no longer silently treated as ATM.

Fresh raw-input native comparisons matched candidate NPV at the reported
precision for future inverse quote (`36.924223`), past direct fixing
(`-399862.888964`), past inverse fixing (`599794.333447`), and as-of direct and
inverse fixing. With `implyTodaysFixings=Y`, a supplied as-of quote is ignored
and both candidate and native return zero for the par case. The FX trade
validation tests and architecture gate pass; no FX tolerance was changed.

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
- **Integration gate follow-up:** the opt-in
  `test_original_ccs_cli_matches_fresh_native_pathwise_outputs` now expects
  exit 0 for completed core analytics and asserts the manifest still reports
  an incomplete overall request with explicit supplemental artifact gaps.
  Other bounded routes that reject unsupported core calculations retain their
  existing nonzero status expectations.
- **Other bounded behavior:** each source adapter remains limited to its
  documented product, market-role, exercise, simulation, and analytic scope;
  unsupported source combinations continue to fail closed. This candidate did
  not run the full repository suite.
