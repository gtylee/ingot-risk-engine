# PythonORE and INGOT raw EUR swap XVA comparison

## Result and scope

This bounded run uses INGOT at canonical parent `2ecb2fc7e787a663f21c22729f12d8faf904452f` and clean PythonORE `79525e96ba022b4a15893132bcf72ef634cf1c9d`. Each engine receives its own temporary copy of `tests/fixtures/scenario_eur_swap/Input`; the runner hashes every copied raw input. The swaption quote file is a synthetic raw fixture, and counterparty/own survival and recoveries are explicitly synthetic. No native ORE executable, reference output replay, or fitted parity tolerance is involved.

The **full raw PythonORE XVA lane is `UNSUPPORTED`** on this input. Its strict curve fitter reports that the `default` pricing market has no recognized `DiscountingCurves` mapping and refuses its generic market-overlay fallback. The PythonORE command exits before producing a comparable trade NPV, exposure profile, or XVA report. Therefore **full PythonORE versus INGOT XVA parity is not established**. The component result below is `DIAGNOSTIC_ONLY` because it shares INGOT's calibrated model parameters and path arrays with an independent PythonORE subprocess.

The common-input component check uses PythonORE's own `LGM1F` bond/numeraire formulas, exposure aggregation, and CVA/DVA integration. It receives exact model times, initial discount factors, LGM states, deflated marks, and closeout paths from the INGOT run as explicit data. This checks the valuation formulas on matched arrays. It does not test independent PythonORE calibration, RNG generation, swap path valuation, or the raw PythonORE XVA workflow.

## Numerical evidence

The fixed workload is one EUR payer swap, 1,024 seeded paths (`seed=53`), 23 exact calendar dates, ACT/365F LGM model clock, and contractual-period-forward projection. INGOT calibrates one 1Y × 5Y normal swaption quote from the raw synthetic quote file with `kappa=0.03`. The source EUR curve has ACT/360 conventions and is explicitly viewed on the ACT/365F model clock. Credit survival is 0.98 for the counterparty and 0.99 for the own obligor at 2027-01-06; both recoveries are 0.40.

| INGOT metric | Estimate | Monte Carlo standard error |
| --- | ---: | ---: |
| Trade NPV at 2026-01-05 | EUR 9,048.993867 | Deterministic at t0 |
| EPE at 2027-01-06 | EUR 21,463.422452 | EUR 706.500180 |
| ENE at 2027-01-06 | EUR 6,755.397752 | EUR 427.966672 |
| EPE at closeout 2027-01-07 | EUR 14,086.726402 | EUR 564.413459 |
| ENE at closeout 2027-01-07 | EUR 10,041.214214 | EUR 506.586580 |
| CVA | EUR 257.341718 | EUR 8.487143 |
| DVA | EUR 40.657905 | EUR 2.570670 |

The JSON artifact records EPE, ENE, and standard errors for all 23 dates. Standard errors use pathwise sample standard deviations divided by the square root of 1,024. CVA/DVA errors apply the fixed loss-given-default and survival decrement to each deflated closeout path. There is one default event at 2027-01-06 and a closeout at 2027-01-07. Paid cashflows in `(default, closeout]` are accumulated to closeout by the modeled numeraire ratio, then deflated once at closeout. The CSA is an explicitly uncollateralized EUR configuration with no margin calls. No FVA is claimed.

On those shared inputs the maximum absolute PythonORE minus INGOT errors are `1.78e-15` for H, `0` for zeta, `2.22e-16` for conditional bonds, `4.44e-16` for numeraires, `3.64e-12` for dated EPE, `1.82e-12` for dated ENE, and `0` for CVA/DVA. The component gate is `PASS` at a declared `1e-8` absolute bound. This bound is a numerical formula check on identical arrays, not a stochastic confidence threshold or a full-engine parity tolerance.

## Other gates on the updated main baseline

The existing current-PythonORE six-swap pricing gate passes **6/6** cases and compares **261 cashflow rows**. Its raw input copies and report contracts remain separate from this XVA diagnostic.

The bounded original ORE Examples run inventories 398 pinned `ore*.xml` entrypoints (336 in its rates/FX subset) and executes 11 selected raw cases. On the updated baseline it classifies **21** original/derived lanes as `PARSE_UNSUPPORTED` and one derived lane as `NOT_REQUIRED`. The original configurations now stop at explicit market selector gaps (`sensitivity`, `eqcalibration`, or `lgmcalibration`); generated cube files are recognized as runtime intermediates and are not copied into raw input. The harness completed, while numerical acceptance is `NOT_ACHIEVED`. It launched no PythonORE reference lane for those Examples because INGOT produced no complete report manifest.

## Reproduce

Historical reproduction uses Python with QuantLib 1.44 and no `INGOT_NATIVE_ORACLE` setting. Set `ORE_SOURCE_ROOT` to the reviewed native checkout. The old XVA diagnostic and matrix reference lanes still expect the pinned external PythonORE source and environment at their configured locations; these commands document that historical comparison, not a portable default regression:

```bash
env -u INGOT_NATIVE_ORACLE PYTHONPATH=src python -B \
  scripts/compare_pythonore_xva.py --paths 1024 --seed 53 \
  --output /tmp/pythonore-ingot-xva.json

env -u INGOT_NATIVE_ORACLE python -B \
  scripts/compare_pythonore.py --lane current --pythonore-root /path/to/pinned/reference \
  --pythonore-python "$(command -v python)" \
  --output /tmp/pythonore-six-current-xva-check.json

env -u INGOT_NATIVE_ORACLE python -B \
  scripts/ore_example_inventory.py --ore-root "$ORE_SOURCE_ROOT" --output /tmp/ore-examples-inventory-xva.json
env -u INGOT_NATIVE_ORACLE python -B \
  scripts/run_ore_examples_fast.py --ore-root "$ORE_SOURCE_ROOT" --python "$(command -v python)" --inventory /tmp/ore-examples-inventory-xva.json \
  --derive-pricing-only --compare-pythonore --timeout 90 \
  --output /tmp/ore-examples-fast-xva.json
```
