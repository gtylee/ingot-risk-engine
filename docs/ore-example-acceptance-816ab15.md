# Original ORE example acceptance at INGOT `816ab15`

Historical scratch artifact names in this note identify the recorded receipts; they are not distributed files or default runtime paths.

> **Checkpoint evidence.** This note preserves the recorded scope, results and limitations of its stated implementation revision; later work may have superseded individual blockers. See [current status](current-status.md) for today’s supported scopes.

The source is the original ORE `Examples` Git tree at `bf423b2bfe863914618ff8062a28c58038a0d0ab`. The inventory reads committed blobs, and each execution lane stages only its hash-checked raw dependency closure. No original XML, quotes, fixings, or source portfolio was changed. No C++ ORE was run.

## Bounded original matrix

The inventory contains 398 original `ore*.xml` entrypoints, including 336 in the rates/FX subset. The bounded run selected 11 cases. It completed 21 original or explicitly derived pricing lanes as `PARSE_UNSUPPORTED`; the sole original NPV/cashflow-only case did not require a derived lane. **Zero original cases passed a complete requested-analytic report manifest.** Consequently original pricing, sensitivity and XVA acceptance are all unsupported for this matrix; a completed harness is not numerical acceptance. The derived lanes disabled analytics only in separate copies and also remain unsupported.

| Original entrypoint | Trades | Active analytics | First explicit gap |
| --- | ---: | --- | --- |
| `Legacy/Example_51/Input/ore.xml` | 2 EUR swaps | NPV, cashflow | `Markets.sensitivity=default` selector |
| `CurveBuilding/Input/ore_discountratio_eur.xml` | 2 | NPV, cashflow, curves | `Markets.eqcalibration=default` selector |
| `MinimalSetup/Input/ore.xml` | 1 EUR swap | NPV, cashflow, curves, simulation, XVA | `Markets.lgmcalibration=libor` selector |
| `Exposure/Input/ore_fx.xml` | 5 | NPV, cashflow, curves, simulation, XVA | `Markets.lgmcalibration=collateral_inccy` selector |
| `Exposure/Input/ore_fra.xml` | 4 | NPV, cashflow, curves, simulation, XVA | Same selector |
| `Exposure/Input/ore_capfloor.xml` | 3 | NPV, cashflow, curves, simulation, XVA | Same selector |
| `Exposure/Input/ore_ccs.xml` | 3 | NPV, cashflow, curves, simulation, XVA | Same selector |
| `Exposure/Input/ore_swaption.xml` | 13 | NPV, cashflow, curves, calibration, simulation, XVA | Same selector |
| `ExposureWithCollateral/Input/ore_mpor.xml` | 3 | NPV, cashflow, curves, XVA | Same selector |
| `CurveBuilding/Input/ore_consistency_ois.xml` | 314 | NPV, cashflow, curves | `Markets.lgmcalibration=ois` selector |
| `MarketRisk/Input/ore_sensi.xml` | 24 | NPV, cashflow, curves, sensitivity | `Markets.lgmcalibration=collateral_inccy` selector |

These are first rejection points, not a claim that accepting the selectors would complete pricing or XVA. Active sensitivity is present only in the MarketRisk row of this matrix and is unsupported. No NPV-only result counts as sensitivity or XVA acceptance. The JSON report contains per-analytic outcomes, staged file hashes, source and runner hashes, selected products, and all original and derived statuses.

## Source-backed market binding

The registry diagnostic resolves the original Example 51 `pricing=default` configuration through `todaysmarket.xml`: `DiscountingCurvesId=xois_eur` and `IndexForwardingCurvesId=default`. It follows the actual EUR curve references into `curveconfig.xml`, then binds 159 distinct risk-factor keys to source quote IDs present on the original as-of market file. The selected portfolio IDs are `Swap_Euribor` and `Swap_OIS`. The EUR discount curve uses 32 deposit/OIS quotes; the five EUR forward index roles use 27, 27, 14, 27, and 32 quotes respectively. The manifest records a registry digest, the raw rates, missing-quote checks, and SHA-256 hashes of source XML, curve configuration, market data and portfolio.

This is a **source binding diagnostic**, not an executable sensitivity result. The original curves are bootstrapped from deposit/OIS/FRA/swap inputs, while the current raw sensitivity repricer requires selected direct-zero source quotes and a supported active sensitivity request. The binder does not convert bootstrapped market rates into invented zero-rate factors or modify the source market config.

## Separate PythonORE pricing gate

The existing six raw swap cases against pinned PythonORE `79525e96ba022b4a15893132bcf72ef634cf1c9d` pass 6/6 with 261 cashflow rows. That gate uses its own supported raw fixtures and does not establish original Example acceptance or XVA parity.

The largest absolute NPV gap is EUR `3.6103006095800083e-7` in `minimal_eur_swap`, versus its declared EUR `5e-7` bound. The next largest is EUR `3.017303242813796e-7` in `eur_ois_bootstrap`. The largest cashflow present-value gap is EUR `5.238689482212067e-10`, versus `1e-8`. These are the highest observed numeric gaps in the six-case report, not tolerances fitted to this run.

Artifacts: `ore-examples-inventory-816ab15.json`, `ore-examples-fast-816ab15.json`, `ore-example-51-registry-816ab15.json`, and `pythonore-six-816ab15.json`.
