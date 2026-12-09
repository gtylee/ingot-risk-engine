# Original ORE Examples coverage

Historical scratch artifact names in this note identify the recorded receipts; they are not distributed files or default runtime paths.

This is a historical source inventory and prioritization snapshot. The earlier bounded acceptance rerun on `be1b549` is documented in [ore-example-acceptance-be1b549.md](ore-example-acceptance-be1b549.md). For later verified gates, start with [current status](current-status.md); classifications below retain their original meaning.

## Source and method

The inventory reads committed Git blobs from the Open Source Risk Engine `Examples` tree at `bf423b2bfe863914618ff8062a28c58038a0d0ab`. `scripts/ore_example_inventory.py` reads the pin with `git ls-tree` and `git cat-file`; it does not read the dirty ORE checkout contents. The inventory includes each `ore*.xml` entrypoint, its recursively resolved raw file closure, source hashes, active analytics, product/trade types, currencies, curve and fixing references, simulation `Market` nodes, model terms, CSA/MPOR terms, exercise terms, and active sensitivity configuration.

The scan found **398 entrypoints**, **392 distinct input configurations** after fingerprinting, and **six duplicate entrypoints**. The rates/FX subset is defined as an entrypoint with a recognized rates or FX product in its resolved portfolio, plus every `CurveBuilding` entrypoint. It contains **336** cases: 266 rates only, 20 FX only, and 50 with both. Dependency closure is complete for 280 entrypoints; 118 have at least one unresolved file reference and are marked open rather than staged.

| Top-level Examples directory | Entrypoints |
| --- | ---: |
| Academy | 3 |
| AmericanMonteCarlo | 12 |
| CreditRisk | 9 |
| CurveBuilding | 14 |
| Exposure | 37 |
| ExposureWithCollateral | 14 |
| InitialMargin | 44 |
| Legacy | 181 |
| MarketRisk | 27 |
| MinimalSetup | 2 |
| ORE-API | 1 |
| ORE-Python | 31 |
| Performance | 11 |
| Products | 1 |
| ScriptedTrade | 1 |
| XvaRisk | 10 |

The static INGOT slice classification is **21** entrypoints that request only NPV/cashflow and **377** that request at least one analytic outside that slice. This is a filter over requested analytics, not an execution result or pricing-product capability claim. The bounded runner records actual parse and execution outcomes separately.

Both scripts stage only dependency-closed raw blobs into a separate temporary tree per engine. They reject paths outside the pinned `Examples` tree, symlinks, and source paths with output/cache/reference components; generated outputs are written below the staging root. A separate derived pricing-only lane retains active NPV/cashflow requests, with cashflow disabled for FX-forward portfolios. It preserves original source bytes and hashes the effective XML. That derived lane never counts as full-example acceptance. No generated ORE output or reference output is committed or used as input. No C++ ORE process is invoked.

## Sensitivity, simulation, and lifecycle inventory

Sensitivity is inactive for cases marked `N/A`; it is not recorded as zero. The inventory found **38** entrypoints with an active sensitivity analytic and **22** unique referenced sensitivity XML configurations. All 38 active sensitivity closures are dependency-closed. Current INGOT sensitivity execution support is `false` for all 38; no NPV-only result is counted as sensitivity coverage.

For each active sensitivity entrypoint, the JSON inventory preserves the analytic parameters, referenced `sensitivity.xml` path, simulation market nodes, configured report file names, and link to detailed configuration records. Each configuration record preserves risk categories, factor identifiers, `ShiftType`, `ShiftSize`, tenor/expiry/strike/quote/node/date fields, shift schemes, and raw delta/gamma/cross-gamma settings. Bump sizes remain source values; the inventory does not infer a common unit or tolerance. Across the 22 unique configs, 356 risk-dimension records declare a bump type: 248 absolute and 108 relative. Declared schemes occur 108 times as `Forward` and 58 times as `Central`. Seven configs declare par risk, nine declare zero risk, and none declare quote risk under the inventory's explicit tag/category scan. Report filenames include `scenario.csv`, `sensitivity.csv`, `crossgamma.csv`, `parsensitivity.csv`, `jacobi.csv`, `jacobi_inverse.csv`, and scenario variants.

The ORE XML supplies output names but not report key schemas. Every sensitivity record therefore says `NOT_IN_INPUT_XML` for report keys. Sensitivity acceptance needs captured report files, versioned headers, key columns, unique nonempty keys, row counts, and hashes. `ComputeGamma` appears in two configs with value `false`; `CrossGammaFilter` appears in 19. These are input settings, not evidence that INGOT computed delta, gamma, or cross-gamma. The detailed inventory keeps those fields separate from factor categories and output declarations.

For simulation-backed cases, the inventory records the raw market node hierarchy from referenced simulation XML rather than inferring a market from output files. It also records curve/fixing config references and raw fixing samples. CSA, collateral, model, and MPOR parameters are attached to each case with source file and XPath evidence. Missing terms are represented as not declared in scanned input, not as numeric zero.

The swaption/callable selector identifies **91** entrypoints for exercise review; 86 have explicit Bermudan-related input terms. Partial exercise was not found by the scan's term matcher. The inventory retains exercise schedules and distinguishes exercise penalties/fees from unrelated upfront fees. Three separate acceptance cases remain required: Bermudan partial exercise, nonstandard exercise schedule, and exercise penalties or fees. Bermudan work stays deferred until linear/cap/floor XVA and lifecycle behavior is settled.

## Bounded INGOT matrix

The selected matrix has 11 raw cases. It ran in Python 3.12.13 with QuantLib 1.44 and `INGOT_NATIVE_ORACLE` unset. Ten original requests reached the strict parser and returned `PARSE_UNSUPPORTED` because the full analytics include `curves`; the EUR swap case already requests only NPV/cashflow and reached execution, where it failed on an unsupported SEK curve quote helper. Ten separate derived pricing-only lanes were attempted; all ten stopped at parser capability or configuration blockers. The runner reports `harness_completed` and `numerical_acceptance_status` separately. Its top-level `PASS` means the harness completed and classified every case; numerical acceptance is `NOT_ACHIEVED`.

| Original entrypoint | Original request | Derived NPV/cashflow result |
| --- | --- | --- |
| `Legacy/Example_51/Input/ore.xml` | `EXECUTION_FAILURE`: `yield curve SEK-IN-USD has no supported quote helpers` | `NOT_REQUIRED` (original already requests NPV/cashflow) |
| `CurveBuilding/Input/ore_discountratio_eur.xml` | `PARSE_UNSUPPORTED`: active `curves` analytic | `PARSE_UNSUPPORTED`: market configuration `default` is not defined |
| `MinimalSetup/Input/ore.xml` | `PARSE_UNSUPPORTED`: active `curves` analytic | `PARSE_UNSUPPORTED`: runner reported market configuration `libor` undefined; pinned ORE `marketimpl.cpp` falls back to `default`, so this is a parser limitation rather than an ORE configuration blocker |
| `Exposure/Input/ore_fx.xml` | `PARSE_UNSUPPORTED`: active `curves` analytic | `PARSE_UNSUPPORTED`: unsupported `fxoption` trade |
| `Exposure/Input/ore_fra.xml` | `PARSE_UNSUPPORTED`: active `curves` analytic | `PARSE_UNSUPPORTED`: unsupported `forwardrateagreement` trade |
| `Exposure/Input/ore_capfloor.xml` | `PARSE_UNSUPPORTED`: active `curves` analytic | `PARSE_UNSUPPORTED`: USD cap/floor is outside current currency slice |
| `Exposure/Input/ore_ccs.xml` | `PARSE_UNSUPPORTED`: active `curves` analytic | `PARSE_UNSUPPORTED`: USD is outside current currency slice |
| `Exposure/Input/ore_swaption.xml` | `PARSE_UNSUPPORTED`: active `curves` analytic | `PARSE_UNSUPPORTED`: unsupported `swaption` trade |
| `ExposureWithCollateral/Input/ore_mpor.xml` | `PARSE_UNSUPPORTED`: active `curves` analytic | `PARSE_UNSUPPORTED`: GBP is outside current currency slice |
| `CurveBuilding/Input/ore_consistency_ois.xml` | `PARSE_UNSUPPORTED`: active `curves` analytic | `PARSE_UNSUPPORTED`: CHF is outside current currency slice |
| `MarketRisk/Input/ore_sensi.xml` | `PARSE_UNSUPPORTED`: active `curves` analytic | `PARSE_UNSUPPORTED`: separate payment-date convention is not represented in the current domain model |

No lane produced a complete report manifest, so **zero** cases were eligible for PythonORE comparison. The requested historical (`e2dff507ce68d30a8f23aa067f4a7112270bf635`) and current (`79525e96ba022b4a15893132bcf72ef634cf1c9d`) PythonORE lanes were not launched. This report makes no new reference parity claim. Native C++ evidence was not refreshed and remains historical.

For a lane to count as accepted, every requested active analytic must have its declared output report, a declared report schema, exact ordered columns, valid unique nonempty typed keys, nonempty rows, correct CSV width, valid required fields and dates, finite numeric values, and a SHA-256 entry. Only field-specific `#N/A` markers present in the INGOT report serializer are accepted. Comparisons use the existing versioned `REPORT_SCHEMAS` contract for NPV/cashflow: explicit key columns, units, per-field absolute/relative tolerances, and exact text columns. Unknown numeric fields or undeclared analytic schemas remain incomplete; no tolerance is fitted from reference outputs.

The output JSON records the full INGOT/ORE commits, Python/QuantLib versions, worktree and effective Python-source hashes, runner command/hash, report contracts, staged file hashes, active sensitivity data, and case statuses. The bounded run artifacts were written outside the repository to `ore-examples-inventory-final.json` and `ore-examples-fast-final.json`.

## Historical next-scenario priorities

| Priority | Original scenario | Why it is next | Current boundary |
| --- | --- | --- | --- |
| Rates baseline | `Legacy/Example_51/Input/ore.xml` | Two `Swap` trades, NPV/cashflow only | Execution reaches pricing; currently fails on the `SEK-IN-USD` quote helper |
| First sensitivity | `Legacy/Example_17/Input/ore_capfloor.xml` | Five EUR `CapFloor` trades; NPV, cashflow, curves, sensitivity; no simulation/XVA analytic | Best compact cap/floor sensitivity seed after curve reports and the risk registry/runner are implemented |
| Plain swap sensitivity | `Legacy/Example_25/Input/ore.xml` | Two EUR `Swap` trades with sensitivity | Adds simulation and XVA, so follow the pricing-only swap and cap/floor gates |
| FX-forward pricing | `CurveBuilding/Input/ore_discountratio_eur.xml` | Two `FxForward` trades using the EUR discount-ratio setup | First unblock market-config resolution; then validate a complete NPV manifest |
| FX sensitivity | `Legacy/Example_71/Input/ore.xml` | `FxForward` plus `Swap`, active sensitivity | USD requires currency support before this becomes a pricing/risk gate |
| Broad risk matrix | `MarketRisk/Input/ore_sensi.xml` | 24 mixed EUR/GBP/USD trades and active sensitivity | Keep later: current parser has a payment-date convention gap plus broad unsupported product/currency coverage |

CSA/MPOR acceptance should follow the multi-currency and exposure lifecycle gates. Secondary municipal, spread, and curve-ratio cases stay last. The inventory already records their raw conventions and terms so those cases can be selected without copying generated data.

## Historical reproduction

Set `ORE_SOURCE_ROOT` to the exact pinned native source checkout and use the reviewed Python/QuantLib environment. This inventory is separate from today's [portable regression fixtures](parallel-unit-tests.md).

```bash
env -u INGOT_NATIVE_ORACLE python -B \
  scripts/ore_example_inventory.py --ore-root "$ORE_SOURCE_ROOT" \
  --output /tmp/ore-examples-inventory-final.json

env -u INGOT_NATIVE_ORACLE python -B \
  scripts/run_ore_examples_fast.py --ore-root "$ORE_SOURCE_ROOT" --python "$(command -v python)" \
  --inventory /tmp/ore-examples-inventory-final.json \
  --derive-pricing-only --compare-pythonore --timeout 90 \
  --output /tmp/ore-examples-fast-final.json
```
