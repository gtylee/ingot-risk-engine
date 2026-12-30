# 0.3.0 installed-wheel example acceptance (30 December 2026)

**22/22 PASS; no failed, timed-out or omitted checks.** This is a dated
acceptance record for the candidate, not a new performance benchmark or a claim
of general ORE parity.

- Tested source commit: `a86bc95a0ac22bc4312657e555daa6a14ffcf748`
- Tested Git tree: `bafb088eef5f6e30b83c55f7f50bb4948396b838`
- Candidate wheel: `ingot-0.3.0-py3-none-any.whl`, SHA-256 `3ea5c12c0c504bea3357bb9032f6dbbc9390d79382c533c98baad024226d9027`
- Python 3.12.13, macOS 26.5 arm64, QuantLib 1.44, NumPy 2.5.5, SciPy 1.18.1,
  CPU Torch 2.15.0, pandas 3.1.2 and matplotlib 3.11.2.
- The module origin was outside the checkout and the installed distribution
  version was 0.3.0; importing `ingot` did not eagerly load Torch. Examples ran
  sequentially in isolated scratch subprocesses using the installed wheel,
  not `src/` on `PYTHONPATH`.
- Executable examples and package sources did not change between the tested
  commit and `e1660acf795ffaf97c4caf361131885df36dee5e` (the only changed file
  was the observation CLI publication regression test). The recorded wheel
  hash identifies the tested artifact, not an unbuilt later release artifact.

Reproduce with the [installed-wheel runner](../../scripts/run_installed_examples.py)
and the [example guide](../../examples/README.md#bounded-serial-installed-wheel-runner):

```sh
python scripts/run_installed_examples.py --python /path/to/wheel-env/bin/python \
  --expected-version 0.3.0 --expanded --aad --helpers \
  --historical /path/to/historical.xml --ordinary /path/to/ordinary.xml
```

| Check | Status | Elapsed (s) | Timeout (s) |
|---|---|---:|---:|
| `pricing` | PASS | 0.845 | 30 |
| `xva` | PASS | 0.993 | 90 |
| `equity` | PASS | 0.181 | 30 |
| `mixed-pricing` | PASS | 0.486 | 45 |
| `aad-numpy` | PASS | 0.515 | 90 |
| `sampled-exposure` | PASS | 0.442 | 90 |
| `mixed-bond-xva` | PASS | 0.436 | 90 |
| `mixed-financing-xva` | PASS | 0.501 | 120 |
| `named-default` | PASS | 0.386 | 30 |
| `stress-domain` | PASS | 0.444 | 90 |
| `historical-help` | PASS | 0.384 | 30 |
| `optional-bonds` | PASS | 0.500 | 120 |
| `convertible-convergence` | PASS | 0.209 | 180 |
| `nonlinear-stress` | PASS | 1.252 | 180 |
| `ten-currency` | PASS | 4.228 | 240 |
| `aad-torch` | PASS | 1.786 | 120 |
| `helper-native_ten_currency_reset_book` | PASS | 0.261 | 30 |
| `helper-notebook_incremental_graph` | PASS | 0.359 | 30 |
| `helper-notebook_stress_proxy_diagnostics` | PASS | 0.569 | 30 |
| `helper-ore_fixture_contracts` | PASS | 0.025 | 30 |
| `helper-ten_currency_fixed_linear_source` | PASS | 0.029 | 30 |
| `historical-replay` | PASS | 1.164 | 120 |

The aggregate measured subprocess runtime was 15.995 seconds on this one
machine and run. All existing example assertions and expected completion
witnesses passed. The first pricing example returned USD 9,133.22 for
`sample-swap` with five contractual cashflows. The calibrated ten-currency
example ran 41 trades / 256 paths / 136 event dates, giving CVA CAD 4,861.08
and DVA CAD 6,168.23. The latter is a synthetic demonstration, not a new
ORE-oracle comparison. Both NumPy and CPU Torch AAD lanes executed.

## Independently checked historical witness

The external replay used public source commit
`0b2fc17a0baa908f883808edb7b250f8c262d783` and the committed
[source manifest](../../tests/fixtures/ore_source_manifest.json) (SHA-256
`a2c47511d8da0a3281c018c8e5f19340225559a8e102c615a44f495667148f79`).
All 12 required raw files were checked individually against their recorded
hashes. A separate scratch copy was transformed into the exact mixed
fixed-leg + deliverable FX forward fixture constructed by
[`test_source_fx_ordinary_and_one_window_reconcile_both_legs`](../../tests/unit/market_risk/test_historical_fx_replay.py).
The matching ordinary and historical XMLs use the 30 December 2019 as-of,
30 December 2016 to 17 January 2017 scenario window, availability
18 January 2017 at 12:00 UTC and cutoff 30 December 2019 at 23:00 UTC.

| Historical P&L (EUR; six decimals) | Pinned native witness | Wheel result |
|---|---:|---:|
| `Swap_20y` | -11814.705342 | -11814.705342 |
| `FXFWD_EURUSD_10Y` | 9577.749441 | 9577.749441 |
| Portfolio | -2236.955901 | -2236.955901 |

The JSON output additionally contained all 85 expected factors, 24 of which
were discount factors. The numbers were checked against the separately
recorded native values in the regression above, rather than merely accepting
a successful script exit. This is one fixed historical window and deliberately
limited portfolio, not broad historical VaR or full XML compatibility.
