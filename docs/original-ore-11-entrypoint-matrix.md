# Original ORE 11-entrypoint matrix

## Run and interpretation

This raw-only matrix used the original examples tree at ORE commit
`bf423b2bfe863914618ff8062a28c58038a0d0ab`, with INGOT at the isolated
acceptance-wave branch based on `acce6a06e695fb6bfa618c120e391bae6f072f4e`.
The original matrix invocation used Python 3.12.13 and QuantLib 1.44. It did
not invoke the ORE executable; the later fresh native comparison is documented
below. The full JSON result is
`/private/tmp/ingot-numerical-acceptance-wave-11-entrypoints-final.json`.

The matrix reports `HARNESS_COMPLETED` because all 11 raw entrypoints and
their requested lanes were classified. This is a harness result, not numerical
acceptance: for that invocation, `numerical_acceptance_status` was
`NOT_ACHIEVED` and `fresh_matched_native_acceptance_status` was `NOT_RUN`.
The matrix counts are one complete original report manifest, one incomplete
original request, nine unsupported original requests, one derived pricing-only
run, and one not-required derived run.

Command used:

```text
PYTHONPATH=src /private/tmp/pythonore-venv/bin/python scripts/run_ore_examples_fast.py \
  --ore-root /Users/gordonlee/Documents/Engine \
  --commit bf423b2bfe863914618ff8062a28c58038a0d0ab \
  --python /private/tmp/pythonore-venv/bin/python \
  --derive-pricing-only --compare-pythonore --compare-recorded \
  --reference-lane historical \
  --output /private/tmp/ingot-numerical-acceptance-wave-11-entrypoints-final.json \
  --timeout 600
```

## Per-entrypoint result

| Original raw entrypoint | Original request | Separate pricing-only lane | Evidence or blocker |
| --- | --- | --- | --- |
| `Examples/Legacy/Example_51/Input/ore.xml` | Complete report manifest accepted | Not required | Pinned recorded NPV and cashflow reports pass. The historical PythonORE pin cannot price this example because its input-only adapter accepts one vanilla swap and this portfolio contains two. |
| `Examples/CurveBuilding/Input/ore_discountratio_eur.xml` | Unsupported | Unsupported | Original request activates the `curves` analytic outside the implemented pricing slice. The derived request references `pricingEnginesFile` outside the raw `Input` directory. |
| `Examples/MinimalSetup/Input/ore.xml` | Requested analytics incomplete | Pricing-only report manifest passes | All 12 emitted report artifacts pass their structural schema, key, and row checks. The original simulation and XVA acceptance remain blocked as described below. |
| `Examples/Exposure/Input/ore_fx.xml` | Unsupported | Unsupported | Active NPV parameters `additionalResults` and `additionalResultsReportPrecision` are not represented. |
| `Examples/Exposure/Input/ore_fra.xml` | Unsupported | Unsupported | Original request activates unsupported `curves`; derived lane does not support trade type `forwardrateagreement`. |
| `Examples/Exposure/Input/ore_capfloor.xml` | Unsupported | Unsupported | Active NPV parameters `additionalResults` and `additionalResultsReportPrecision` are not represented. |
| `Examples/Exposure/Input/ore_ccs.xml` | Unsupported | Unsupported | Active NPV parameters `additionalResults` and `additionalResultsReportPrecision` are not represented. |
| `Examples/Exposure/Input/ore_swaption.xml` | Unsupported | Unsupported | Active NPV parameters `additionalResults` and `additionalResultsReportPrecision` are not represented. |
| `Examples/ExposureWithCollateral/Input/ore_mpor.xml` | Unsupported | Unsupported | Original request activates unsupported `curves`; derived lane does not support the configured stub first dates. |
| `Examples/CurveBuilding/Input/ore_consistency_ois.xml` | Unsupported | Unsupported | Original request activates unsupported `curves`; derived lane lacks the referenced `./Rule`. |
| `Examples/MarketRisk/Input/ore_sensi.xml` | Unsupported | Unsupported | Original request activates unsupported `curves`; derived lane does not support the configured EUR swap pricing engine. |

Raw dependency resolution completed for all 11 source entrypoints. The
unsupported outcomes above are INGOT parser or implementation scope results,
not missing raw input files.

## MinimalSetup structural and numerical evidence

The original MinimalSetup CLI emitted the 12 reports requested by its active
analytics, and every report passed its structural schema and key checks. Its
internal consistency checks also passed. The request is still explicitly
incomplete: the current joint EUR/GBP/FX model and cube are not native-equivalent,
and the source pathwise closeout/CVA acceptance gate remains open.

The post-pricing comparison against pinned `ExpectedOutput/xva.csv` found
matching schema and keys but numerical differences at 1,000 paths. The
candidate CVA is €19,958.58 versus recorded €19,538.43, a €420.15 difference.
Diagnostic DVA (not requested by the original XML) is €24,672.55 versus
€24,467.79, a €204.76 difference. Basel EPE and EEPE each differ by
€24,491.80. The fast path diagnosis below identifies a sample-count mismatch
behind these fixture differences; it does not close native acceptance.

For the independent PythonORE pricing-only comparison, the reference process
used the pinned PythonORE commit
`e2dff507ce68d30a8f23aa067f4a7112270bf635`. Its isolated reference input view
maps the four original `Markets` selectors (`lgmcalibration`, `fxcalibration`,
`pricing`, `simulation`) from `libor` to `default`, the resolved sole default
market in the pinned ORE source. The original XML SHA-256 is
`5e40e2e3ba2e130bede875567ca9ad906c61fd7af26d4eed1cf71cb145d8079a`; the
reference-only projected XML SHA-256 is
`8552f1f9f0ab0edf3516413a8a39775a9e8b034afc2c1fdf0ed1905b0cd38aa7`. The
projection is confined to the reference subprocess staging directory and does
not alter the raw input or INGOT run.

That derived pricing comparison passes its declared tolerances: the NPV
maximum absolute error is `3.6103006095800083e-7` against `5e-7`; maximum
cashflow present-value error is `5.238689482212067e-10`, coupon/fixing error is
`2.917470084962126e-11`, accrual error is `4.4444004032584417e-11`, and
discount-factor error is `4.9204973429084475e-11`. This evidence covers only
pricing-only NPV and cashflows, not simulation or XVA.

The recorded Example 51 comparison passes. The overall recorded-output
diagnostic status is therefore `PASS`, while MinimalSetup's separate XVA
comparison is `DIFFERS_FROM_RECORDED`. That matrix invocation did not run a
fresh native ORE process.

### MinimalSetup sample-count diagnosis

The pinned raw `simulation.xml` requests `Samples=1000`. The recorded
`ExpectedOutput/rawcube.csv`, however, contains 4,051 rows: one t0 value and
50 sample values at each of 81 future dates. Its 82-row exposure profile is
consistent with those same 50 paths. A source-bound INGOT run using 50 paths,
seed 42, and the unchanged pinned inputs computes CVA €19,538.4287457, DVA
€24,467.7884689, and Basel EPE/EEPE €123,383.1683332. Each rounds to the
recorded XVA value at cents. Recomputing profile EPE and ENE from the first 50
paths in the 1,000-path run matches all recorded dates within €0.0049, also
within the report's cent rounding. The 4,051 recorded raw-cube marks align by
date and sample with the corresponding first 50 candidate marks; their maximum
absolute difference is €0.0312. This small path-mark difference remains
numerical evidence against claiming exact native parity. This was an INGOT
path-count diagnosis; it did not compare with a fresh native run.

The 1,000-path run computes CVA €19,958.58, DVA €24,672.55, and Basel
EPE/EEPE €147,874.97. This explains the observed recorded-output differences
as an effective 50-path reference fixture compared with the 1,000-path raw
request. It is a fast diagnostic using the INGOT path engine; it is not a
fresh native ORE comparison or proof that the native simulation implementation
matches. No market or model inputs were fitted to the recorded values. The
full path-count comparison is saved at
`/private/tmp/ingot-numerical-acceptance-wave-minimalsetup-xva-pathcount.json`.

### Fresh native ORE comparison (2026-12-06)

The final fresh native run used the optional native lane in the shared runner.
It used the raw 11-file dependency closure from ORE commit
`bf423b2bfe863914618ff8062a28c58038a0d0ab`; the native and INGOT staged input
hash maps were identical. The executable reported ORE `1.8.15.0`, and its
SHA-256 was
`4a41fe08895fed4868107e225119b29e47e6af86c71512071d363ca6d84e53c4`. The
native source checkout and relevant C++ paths were clean at the pinned commit,
and the executable's CMake cache pointed to that checkout. The executable did
not expose an embedded Git hash, so the manifest records the executable hash
and checkout/build binding instead of claiming a signed binary attestation.
The native run took 13.81 seconds; ORE's own output reported 1,000 samples.
The input's default ORE thread count and numerical library thread limits were
both set to one.

Every report below had identical headers and complete matching keys. Pricing
and market reports match to their printed precision: the one NPV row is
€1,335.214177 in both outputs; all 60 cashflow keys match, with maximum
present-value difference `1.1641532182693481e-10` EUR; and the 240 curve/date
keys have maximum discount-factor difference `1.1102230246251565e-15`.

The 1,000-path simulation outputs are not pathwise equivalent. Both cubes have
40,001 keyed rows; 233 cube values differ, with maximum absolute difference
€0.062. All 243,000 scenario-data keys match, but 240,338 values differ; the
maximum absolute difference is `0.001113851606788785`. The raw and net cube
reports each have 81,001 keyed rows; 4,418 values differ in each, with maximum
absolute difference €0.0625. In the 82-row netting exposure profile, the
maximum differences are €0.01 for EPE/ENE, €0.04 for PFE, and €0.01 for Basel
EE/EEE. The trade profile has one €1 difference in ENE and one in PFE.

The two XVA keys match exactly at the report's two-decimal precision: CVA is
€19,958.58, DVA is €24,672.55, and Basel EPE/EEPE are each €147,874.97. These
rounded aggregate matches do not establish native XVA parity because the
scenario and pathwise mark reports differ. The runner therefore reports
`fresh_matched_native_diagnostic_status=COMPLETE`,
`fresh_matched_native_acceptance_status=NOT_ACHIEVED`, and leaves the original
simulation/XVA request incomplete. No native output was read by INGOT runtime
code or copied into an oracle record. The complete keyed comparison manifest
is `/private/tmp/ingot-minimal-native-bf4232-20261206-run2/native-comparison.json`.

### Precision diagnosis of the remaining report differences

The maximum scenario-data difference is a real scenario-value mismatch, not a
text or float32 serialization effect. It occurs at scenario file date 61
(zero-based matrix row 60), sample 596, `EUR-EONIA`: native
`0.0570732270548735` versus INGOT
`0.055959375448084714`, an absolute difference of `0.001113851606788785`
(about 11.14 basis points). ORE's `saveAggregationScenarioData()` writes
`max_digits10` for doubles, and INGOT writes 17 significant digits. At the
first observation, the cross-path mean differs by 4.41 bp for EONIA and 2.07
bp for EUR-EURIBOR-6M; the corresponding numeraire values agree to floating
precision. The correction belongs in the source-bound model/scenario-fixing
comparison (`calibration/minimal_setup/joint` and
`adapters/report_inputs/minimal_setup_simulation.py`), not in CSV tolerances.
The present result does not isolate which native model or fixing convention
causes the drift, so native path/XVA acceptance remains open.

The largest raw/net cube difference, EUR `0.0625` near a mark of EUR 911,000,
is one float32 spacing at that magnitude, consistent with both cubes declaring
`usesDblPrc : false`. This explains the granularity of that maximum, but not the
full set of cube differences: the source scenario values above already differ
before cube serialization.

The EUR 1 trade PFE difference on 2019-08-05 is fully explained by report
rounding. In both raw cubes, ORE's source quantile rule selects sorted index
949 (the 950th of 1,000 samples) and returns exactly EUR 890,730.5. ORE's
trade exposure CSV uses precision zero with QuantLib `Rounding::Closest`
(ties round up), so it prints `890731`. The historical INGOT report used
Python ties-to-even and printed `890730`; the current report serializer now
uses ORE's half-away-from-zero rounding, with positive and negative tie tests.
The saved comparison remains the pre-fix diagnostic, while the underlying PFE
is identical. The separate EUR 1 trade ENE difference on 2032-02-05 is not
yet explained: the four-decimal raw-cube
samples reconstruct means of EUR 71,034.4987069 (native) and EUR
71,034.4986940 (INGOT), only EUR 0.0000129 apart and both below the EUR
71,034.5 rounding boundary, while the trade reports show EUR 71,035 and EUR
71,034. This needs a row-level reconciliation against the unrounded native
exposure cube before it can be called a formatting-only difference. No
tolerance was widened and no parity claim is made for this unresolved row.

### Next owner contract: MinimalSetup model fixings

Keep the 11.14 bp scenario mismatch isolated to the joint-model and fixing
lane. Bind the candidate model parameters, process clock, selected EUR
discount/forward curves, factor order and path IDs to one exact source run.
Compare the conditional `EUR-EONIA` and `EUR-EURIBOR-6M` values sample-by-sample
with the pinned ORE `LgmImpliedYtsFwdFwdCorrected` construction, starting with
scenario file date 61/sample 596 and the first-date cross-path means recorded
above. Reconcile model calibration/proRata conventions and calendar/value-date,
maturity and accrual conventions separately before changing the fixing
adapter. Preserve the shared `ScenarioPaths` identity and do not change XVA
metrics to compensate for scenario drift. Keep this work separate from the
CCS Gaussian ownership refactor and selected-market consolidation. The PFE
rounding correction is already covered by its report-serializer regression;
the ENE row still requires its own raw-cube reconciliation.

Reproduce the lane with:

```text
/private/tmp/pythonore-venv/bin/python scripts/run_ore_examples_fast.py \
  --ore-root /Users/gordonlee/Documents/Engine \
  --commit bf423b2bfe863914618ff8062a28c58038a0d0ab \
  --python /private/tmp/pythonore-venv/bin/python \
  --case Examples/MinimalSetup/Input/ore.xml \
  --native-ore /Users/gordonlee/Documents/Engine/build/apple-make-relwithdebinfo-arm64/App/ore \
  --native-source-root /Users/gordonlee/Documents/Engine \
  --output /private/tmp/ingot-minimal-native-bf4232-20261206-run2/native-comparison.json \
  --timeout 300
```

The runner's frozen lane interface is:

```text
--native-ore <pinned executable>
--native-source-root <matching pinned ORE checkout>  # defaults to --ore-root
```

It currently applies to `Examples/MinimalSetup/Input/ore.xml`. The native lane
verifies the source commit, clean engine source paths, CMake source root,
executable hash, and ORE version; stages its own raw dependency closure; and
writes native output only inside its isolated temporary case directory. The
case manifest is `native_ore_reference`; its comparison payload uses schema
`ingot-native-ore-keyed-report-comparison-v1` and keys NPV by trade, cashflows
by trade/leg/cashflow, simulated artifacts by their native date/sample/key
coordinates, cubes by trade or netting set/date/sample/depth, exposure by
entity/date, and XVA by trade/netting set. This API keeps source selection,
input staging, and report comparison stable for the product and market lanes.

## Scoped lane integrations after the matrix run

The isolated acceptance branch also includes two completed source-bound lanes:

| Commit | Scope | Numerical evidence | Boundary |
| --- | --- | --- | --- |
| `c39db74` | Bind source-priced CCS/FRA marks and paid ledgers to the existing CSA closeout kernel. | 17 focused tests pass, including zero-volatility CCS marks against an independent deterministic price (`2e-6` absolute bound), zero-volatility FRA t0/payment/maturity checks, and explicit gap-ledger closeout conservation. | The original CCS netting source has `ActiveCSAFlag=false`; the closeout adapter requires caller-resolved active CSA terms. The original CCS/FRA report requests remain unsupported by the generic matrix parser, so no full XVA acceptance is claimed. |
| `a786bac` | Build configured zero-spread and USD SIFMA BMA ratio curves from pinned ORE raw configuration, quotes, and fixings. | 7 focused tests pass. On the exact pinned raw files, 10 zero-spread quotes reprice with maximum error `4.683753385137379e-17`; all 16 BMA ratio pillars reprice with maximum absolute quote residual `1.391533555050728e-10`. | The original `ore_discountratio_eur.xml` uses a `DiscountRatio` segment, outside this builder's ZeroSpread/BMA support. It remains unsupported in the generic matrix. |
| `85c4152` | Resolve supported ORE stress dimensions to registered raw quotes and reprice base and simultaneous-stress states. | 86 focused risk/sensitivity tests pass. On the EUR swap fixture, base NPV `1335.2141766389686`, stressed NPV `-31578.393348048194`, and P&L `-32913.60752468716`; an independent raw-state rebuild agrees within `1e-10`. The FX fixture moves `EUR/GBP` from `0.75` to `0.7575` and independently reprices. | Support is limited to direct discount/index zero-rate quotes and oriented FX spots. Par, spreaded-structure, and cap/floor surface stresses remain unsupported. The original MarketRisk request is not accepted by this subset. |
| `13f8293` | Resolve a same-currency ORE `CallableSwapData` subset with schedules, notices, and exercise fees. | 59 focused tests pass, including coterminal regression checks. The first raw exercise price differs from an independent QL notice-date cashflow sum by about `1.35e-6`, inside a `2e-6` bound. | The six-date fee schedule has notice-to-payment lags `(6, 7, 7, 7, 7, 6)`; it fails closed because QL accepts one common rebate lag. Fractional exercise is absent from the pinned ORE schema. Multi-currency legs/fees are unsupported. No full CallableSwap basket acceptance is claimed. |
| `f4aa2d3` | Produce source-bound original Exposure cap/floor/collar and EUR/USD FX product marks and paid amounts on caller-supplied domestic paths. | 14 focused tests pass. Zero-rate-volatility t0 cap/floor marks match the deterministic source route within `1e-7` EUR; live FX forward/call/put t0 marks match source-bound valuations within `1e-7`. | Paths, rate/FX parameters, and correlations are caller supplied. The lane does not calibrate ORE's model or random sequence and does not add credit, collateral, CLI, full report, or XVA support. |

The architecture gate remains at 0 current, 0 new, and 0 stale findings after
these integrations. These scoped lanes do not change the original-entrypoint
acceptance status. The separate fresh native comparison is documented above.

For the cap/floor portfolio, the source t0 marks are `cap_01 = -29179.0296961043`,
`floor_01 = 15880.8724836583`, and `collar_02 = 13298.1572124458` EUR. Under a
32-path rate-shock diagnostic, cap and floor paid cash amounts are nonzero and
the collar paid ledger cancels pathwise under the source signs. For the FX
portfolio, the live t0 marks are EUR forward `179397.7919009`, call
`255094.0689081`, and put `75717.5081811`; expired and matured source trades
remain explicit zero rows. These path outputs are bounded product diagnostics;
the original FX/cap-floor entrypoint report gates remain open.
