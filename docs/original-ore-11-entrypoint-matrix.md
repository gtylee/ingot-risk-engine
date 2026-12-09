# Original ORE 11-entrypoint matrix

Historical scratch artifact names in this note identify the recorded receipts; they are not distributed files or default runtime paths.

> **Checkpoint evidence.** This note preserves the recorded scope, results and limitations of its stated implementation revision; later work may have superseded individual blockers. See [current status](current-status.md) for today’s supported scopes.

## Run and interpretation

This raw-only matrix used the original examples tree at ORE commit
`bf423b2bfe863914618ff8062a28c58038a0d0ab`, with INGOT at the isolated
acceptance-wave branch based on `acce6a06e695fb6bfa618c120e391bae6f072f4e`.
The original matrix invocation used Python 3.12.13 and QuantLib 1.44. It did
not invoke the ORE executable; the later fresh native comparison is documented
below. The full JSON result is
`ingot-numerical-acceptance-wave-11-entrypoints-final.json`.

The matrix reports `HARNESS_COMPLETED` because all 11 raw entrypoints and
their requested lanes were classified. This is a harness result, not numerical
acceptance: for that invocation, `numerical_acceptance_status` was
`NOT_ACHIEVED` and `fresh_matched_native_acceptance_status` was `NOT_RUN`.
The matrix counts are one complete original report manifest, one incomplete
original request, nine unsupported original requests, one derived pricing-only
run, and one not-required derived run.

Historical command, with a caller-supplied `ORE_SOURCE_ROOT` and the compatible Python environment. The legacy comparison option also required the exact historical reference checkout at the runner's configured lane (the old runner is not a general portable CI command):

```text
PYTHONPATH=src python scripts/run_ore_examples_fast.py \
  --ore-root "$ORE_SOURCE_ROOT" \
  --commit bf423b2bfe863914618ff8062a28c58038a0d0ab \
  --python "$(command -v python)" \
  --derive-pricing-only --compare-pythonore --compare-recorded \
  --reference-lane historical \
  --output /tmp/ingot-numerical-acceptance-wave-11-entrypoints-final.json \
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
incomplete: the current joint EUR/GBP/FX model's pathwise cubes and exposure
outputs are not yet native-equivalent, and the source pathwise closeout/CVA
acceptance gate remains open.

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
`ingot-numerical-acceptance-wave-minimalsetup-xva-pathcount.json`.

### Fresh native ORE comparison (2026-12-06)

This section records the first fresh native comparison, before the later
sampled-fixing correction. Its scenario residuals are superseded by the
post-fixing raw-only recheck below; the native output remains the same saved
reference and was not rerun for that recheck.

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
is `ingot-minimal-native-bf4232-20261206-run2/native-comparison.json`.

### Raw-only cube-precision recheck (2026-12-06)

The source-bound adapter now applies the pinned ORE XVA cube precision before
exposure aggregation. MinimalSetup omits `xva.useDoublePrecisionCubes`; the
pinned input reader defaults it to `false`. ORE therefore stores future cube
samples and non-multipath EPE/ENE profile values in float-backed cubes while
keeping t0 values in double precision. INGOT casts future marks to float32
before EPE/ENE/PFE aggregation, then applies the float32 profile storage
boundary to EPE/ENE. Its explicit double-precision branch retains binary64
marks and profiles. The change is confined to the MinimalSetup source adapter;
the general exposure kernel and raw simulation paths are unchanged.

Pinned source evidence is in `OREAnalytics/orea/app/oreapp.cpp:2519`,
`OREAnalytics/orea/aggregation/exposurecalculator.cpp:52-57, 162-230`, and
`OREAnalytics/orea/aggregation/postprocess.cpp:144-145, 162-170`. The boundary
test verifies both modes and preserves t0. On 2032-02-05 the candidate's
binary64 ENE mean `71034.4985275` becomes float32 `71034.5`, yielding native
report value `71035`. On 2019-08-05 its binary64 950th order statistic
`890730.4721731467` becomes float32 `890730.5`, yielding native report value
`890731`. Both trade rows now match the saved native report; all EPE, ENE, and
PFE rows also match for both trade and netting-set profiles.

The original MinimalSetup input was rerun with 1,000 paths and seed 42. All 11
raw dependency files match the saved native run's SHA-256 values, and the
pre-fix and post-fix path artifact hashes are identical. The run wrote to
`ingot-minimalsetup-precision-final-2e621b5-20261206`; it did not
invoke ORE or read native output into INGOT. It exits 2 because the original
simulation/XVA request remains incomplete. The saved native reference is
`ingot-minimal-native-bf4232-20261206-run2/Examples/MinimalSetup/Output`.

All report headers and row keys match. The complete comparison is recorded in
`ingot-minimalsetup-precision-comparison-20261206.json`.

| Report | Matched keys | Differing numeric cells | Maximum absolute difference |
| --- | ---: | ---: | ---: |
| `npv.csv` | 1 | 0 | 0 |
| `flows.csv` | 60 | 12 | `1.1641532182693481e-10` EUR |
| `curves.csv` | 240 | 179 | `1.1102230246251565e-15` discount factor |
| `cube.csv.gz` | 40,001 | 233 | `0.062000000034458935` EUR |
| `scenariodata.csv.gz` | 243,000 | 210,034 | `3.4644056512433963e-9` in stored scenario values |
| `rawcube.csv` | 81,001 | 4,418 | `0.0625` EUR |
| `netcube.csv` | 81,001 | 4,418 | `0.0625` EUR |
| netting exposure | 82 | 103 | `0.02` EUR |
| trade exposure | 82 | 18 | `1` EUR |
| `xva.csv` | 2 | 0 | 0 at printed precision |

The remaining exposure differences are in Basel measures: netting-set
`BaselEE` differs on 15 cells by at most €0.02, `BaselEEE` on 72 cells by at
most €0.02, and `TimeWeightedBaselEEPE` on 16 cells by at most €0.01. Trade
`BaselEE` differs on two cells by at most €1, and trade
`TimeWeightedBaselEEPE` on 16 cells by at most €0.01. The printed NPV and XVA
rows match; this does not establish pathwise XVA parity.

For an economic scale, the maximum raw/net-cube difference is `0.0000625` bp
of the €10m trade notional; the maximum `cube.csv.gz` difference is
`0.000062` bp. The largest raw/net-cube difference is one float32 spacing at
€911,051.75. Across all differing rows, report-decimal-to-float32-spacing
ratios have median / 95th / 99th / maximum values of `1.004 / 3.998 / 13.698 /
42.022` for `cube.csv.gz`, and `0.0032 / 0.0512 / 1.024 / 26.214` for each
raw/net cube. These are ratios computed from the serialized decimals, not exact
ULP distances between native in-memory operands: the cube report prints three
decimals and the raw/net reports print four. Casting INGOT's high-precision
marks to float32 and formatting them reproduces all 81,001 candidate raw-cube
rows exactly. Native unrounded cube values are unavailable, so the remaining
cross-engine cube differences are not classified as serialization-only.

Sampled fixings remain within `1.09e-11` for EUR-EONIA and EUR-EURIBOR-6M;
the EUR numeraire maximum error is `3.4644056512433963e-9`. Calibration quote
residuals are unchanged at EUR `9.332812300755222e-16`, GBP
`1.0234868508263162e-16`, and GBPEUR `1.3877787807814457e-16`. The candidate's
1,000-path simulation artifact hashes, high-precision mark-cube hash,
float-backed deflated-cube hash, and calibration residuals match the pre-fix
run exactly.

Focused exposure and nonlinear model regressions passed: 17 tests. The
architecture gate reports 0 current, 0 new, and 0 stale findings. The full
suite was not rerun for this focused change. Native numerical acceptance
remains `NOT_ACHIEVED`: pathwise cube and scenario differences and the Basel
profile residuals remain open, and the original simulation/XVA request is
still incomplete. The saved comparison reference was reused; no new native
ORE run was made.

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
