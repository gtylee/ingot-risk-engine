# Selected source calibration in MarketRisk

The single-currency MarketRisk swap route now publishes calibration evidence for the pricing role’s actual discount and projection curves. It uses the existing source calibration builder and signed helper cashflow renderer. The scoped reports are published in the same transactional generation as the nine standard MarketRisk reports:

- `todaysmarketcalibration_rates_scoped.csv`
- `todaysmarketcalibration_cashflows_rates_scoped.csv`
- `todaysmarketcalibration_coverage.json`

A selected-source artifact is complete only when every selected curve and its full helper ledger are available. It never uses the generic whole-market calibration filenames for this subset. When the calibration companion is off, the generation contains the same nine standard reports and no calibration files.

## Native evidence

The six receipts use one `SWAP_EUR` trade with the EUR 6M projection mapping, then the same trade after mapping `EUR-EURIBOR-6M` to the configured EUR 3M curve. The native ORE binary was built from source commit `bf423b2bfe863914618ff8062a28c58038a0d0ab`; its SHA-256 was `4a41fe08895fed4868107e225119b29e47e6af86c71512071d363ca6d84e53c4`.

For every case, ORE wrote its native `todaysmarketcalibration.csv` and `todaysmarketcalibration_cashflows.csv`. Ingot wrote the three scoped files above. Ingot’s separate `curves.csv` analytic remains `DEFERRED` in this route; that is not the status of the selected-source calibration companion.

| Case | Active curve / 10Y quote | Market quote | Ingot implied par | Pillar | Forward |
| --- | --- | ---: | ---: | --- | ---: |
| Baseline | EUR6M / `.../6M/10Y` | 0.006948 | 0.006948000000000028 | 2026-02-09 | 0.01534284 |
| Active EUR6M +1bp | EUR6M / `.../6M/10Y` | 0.007048 | 0.007047999999999959 | 2026-02-09 | 0.01482231 |
| Inactive EUR3M +1bp | EUR6M / `.../6M/10Y` | 0.006948 | 0.006948000000000028 | 2026-02-09 | 0.01534284 |
| Mapping to EUR3M | EUR3M / `.../3M/10Y` | 0.005694 | 0.005694000000014129 | 2026-02-09 | 0.01605201 |
| Active EUR3M +1bp | EUR3M / `.../3M/10Y` | 0.005794 | 0.005794000000000027 | 2026-02-09 | 0.01553383 |
| Inactive EUR6M +1bp | EUR3M / `.../3M/10Y` | 0.005694 | 0.005694000000014129 | 2026-02-09 | 0.01605201 |

The corresponding selected references are `Yield/EUR/EUR1D` plus `Yield/EUR/EUR6M` or `Yield/EUR/EUR3M`. ORE’s native calibration output has `mdQuote` and `calibrationError` at eight decimal places, but no exact `impliedQuote` field. At that emitted precision, `mdQuote + calibrationError` agrees with the Ingot helper-implied quote rounded to eight decimals.

The signed helper ledger includes both legs. Cashflow identities and signs agree. A few amount cells differ from ORE only in the final printed decimal (maximum absolute difference about `1.01e-10`); they are recorded as small floating-point differences rather than exact text parity. The six-case detail is in [the comparison receipt](evidence/market-risk-selected-source-calibration.json).

At native report precision, selected `SWAP_EUR` NPV agrees to six decimals in all six cases. Its 67 sensitivity rows and 11 par-sensitivity rows match the native outputs exactly. Bumping the inactive 3M quote under the EUR6M mapping left the selected trade’s NPV, cashflow, sensitivity, and par-sensitivity rows unchanged; after mapping to EUR3M, bumping the inactive EUR6M quote did the same.

## Publication checks and limits

Public `ingot` CLI runs exercised the selected-source companion on all six cases. Tests also verified the exact nine-file generation with the companion off, and that a missing helper or a source changed during construction leaves the prior report generation and manifest byte-for-byte intact. A reversible EUR1D curve override restores priced reports while updating the source hash in coverage to the restored input bytes.

## Installed-wheel gate

The candidate wheel was built from commit `2adb12576f3caad34eb8e42a5e90783f6ac4957f` using `setuptools 84.2.1` from the read-only uv cache. Its SHA-256 is `e1ce4c6a333cd1b2d89f48cfd24a52d12fb08335a0b676f0979c98b47041279e`. It was installed offline into `/private/tmp/ingot-eur-selected-wheel-gate-1225/venv`. With `PYTHONPATH` unset, both `ingot` and `source_calibration_reports` resolved from that venv’s `site-packages`; the wheel’s two calibration modules matched the committed source bytes. The six public CLI comparisons were rerun from this installed wheel against the existing pinned ORE outputs.

Installed-wheel negative controls passed. With the companion off, the manifest listed exactly the nine standard reports and `market_calibration` was `NOT_REQUESTED`. Under each pricing mapping, bumping the inactive 10Y quote left the selected trade’s NPV, cashflow, sensitivity, and par-sensitivity rows byte-identical (1 NPV, 60 flow, 67 sensitivity, and 11 par-sensitivity rows). Removing the active EUR6M 10Y quote returned 255 and left the prior 14-file generation and manifest byte-for-byte unchanged. A mid-build mutation of the bound market source, exercised through the installed package’s CLI main, also returned 255 with `source calibration files changed during report construction` and preserved its prior 14-file generation. The precise hashes are recorded in [the comparison receipt](evidence/market-risk-selected-source-calibration.json).

A two-swap CLI cross-check was attempted, but the existing multi-swap route stopped with `selected MarketRisk portfolio has no FX-forward trades`; the six primary cases remain single-swap ORE/Ingot comparisons.

This candidate was staged from local commit `37d1af58acbde731984e7c41d92af45fff2aedb1` (tree `8d8c6c2d637167325de97c2b3aeea34bb7bc2d87`) because the exact #78 commit object was unavailable locally. The parent thread reported #78 merged at `69dc39a6c876a79466cbae97d285763cc9383e4a` and confirmed the accepted #78 tree as `8d8c6c2d637167325de97c2b3aeea34bb7bc2d87`; the merge object itself is not in this local clone, so remote tree identity could not be rechecked. That did not block the wheel build or installed-wheel gate.
