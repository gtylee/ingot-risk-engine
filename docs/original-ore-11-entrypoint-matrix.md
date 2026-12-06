# Original ORE 11-entrypoint matrix

## Run and interpretation

This raw-only matrix used the original examples tree at ORE commit
`bf423b2bfe863914618ff8062a28c58038a0d0ab`, with INGOT at the isolated
acceptance-wave branch based on `acce6a06e695fb6bfa618c120e391bae6f072f4e`.
The run used Python 3.12.13 and QuantLib 1.44. It did not invoke the ORE
executable. The full JSON result is
`/private/tmp/ingot-numerical-acceptance-wave-11-entrypoints-final.json`.

The matrix reports `HARNESS_COMPLETED` because all 11 raw entrypoints and
their requested lanes were classified. This is a harness result, not numerical
acceptance: the overall `numerical_acceptance_status` is `NOT_ACHIEVED`, and
`fresh_matched_native_acceptance_status` is `NOT_RUN`. The matrix counts are
one complete original report manifest, one incomplete original request, nine
unsupported original requests, one derived pricing-only run, and one
not-required derived run.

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
matching schema and keys but numerical differences. The candidate CVA is
€19,958.5839 versus recorded €19,538.43, a €420.15 difference. Diagnostic DVA
(not requested by the original XML) is €24,672.5481 versus €24,467.79, a
€204.76 difference. Basel EPE and EEPE each differ by €24,491.80. These are
diagnostics only; none are used to accept MinimalSetup or claim native parity.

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
comparison is `DIFFERS_FROM_RECORDED`. No fresh native ORE process was run.
