# One-window ORE historical replay for a fixed leg and deliverable FX

The example reads one ORE historical window and values fixed EUR cashflows and one plain physical forward buying EUR and selling USD. It holds the book and valuation date fixed. The pricing role must resolve to EUR-EONIA and USD-IN-EUR with its configured EUR and USD projection dependencies. The separate USD-FedFunds role is used by the USD projection bootstrap. In the archived scenario, `FXSpot/USDEUR/0` is EUR per USD.

At the 2019-12-30 valuation date, the 2016-12-30 to 2017-01-17 window uses absolute discount-factor nodes with log-linear interpolation and flat-zero extrapolation. Rates shocks use log discount-factor returns. The FX shock is a relative return on the spot-settlement quote. Each scenario uses its own selected discount curves to roll that quote to valuation date.

| Trade | ORE P&L in EUR |
|---|---:|
| EUR fixed coupon leg | -11814.705342 |
| Physical EUR/USD forward | 9577.749441 |
| Sum of printed rows | -2236.955901 |

Pinned native ORE `bf423b2bfe863914618ff8062a28c58038a0d0ab` built both trades and reported their `All/All` P&L to six decimals. The historical analytic exposes the trade P&L difference. Its report does not expose native PVs for the separate FX legs or the applied native discount vector. INGOT reports its own two signed FX leg contributions and factor inventory. The ordinary CLI covers NPV for this mixed book.

## Reproduce the installed-wheel check

Stage the public input corpus from OpenSourceRisk/Engine at the commit in `tests/fixtures/ore_source_manifest.json` with `scripts/stage_test_sources.py`. Point `INGOT_TEST_SOURCE_ROOT` to the staged directory. In an isolated environment with the built INGOT wheel, QuantLib 1.44 and pytest installed, run:

```sh
INGOT_TEST_WHEEL_CLI=/path/to/wheel-env/bin/ingot \
  /path/to/wheel-env/bin/python -m pytest -q tests/unit/market_risk/test_historical_fx_replay.py
```

The test derives a two-trade book from the fixed leg in `tests/fixtures/minimal_eur_swap/Input/portfolio_swap.xml` and the physical `FXFWD_EURUSD_10Y` in public `Examples/MarketRisk/Input/portfolio.xml`. It uses the unchanged public `HistSimVar` market, conventions, fixings and ordered scenario archive. It checks both trade values and their sum at native report precision, zero moves, the inverse FX coordinate, and missing or substitute curve roles. CI stages the pinned public inputs and uses only the printed native P&L constants as its oracle.

To rerun the native reference, use the same derived portfolio and unmodified public market inputs with `Examples/MarketRisk/Input/ore_histsimvar.xml`. Set the historical period to `2017-01-17,2017-01-17`, quantile to `0.95`, tradePnl to `Y`, and includeExpectedShortfall to `N`. Keep `mporDays=10`, `mporCalendar=USD` and overlapping periods enabled. Select a new output directory. The pinned native executable used for this check had SHA-256 `4a41fe08895fed4868107e225119b29e47e6af86c71512071d363ca6d84e53c4`. The unchanged archive `HistSimVar/scenarios.csv` has SHA-256 `5026f26c680b22d5712f33c94721a8070dd5e91b758603c5392200683294ba09`.

Use the historical XML and a separate ordinary XML with identical holdings and market source files. The ordinary XML activates NPV in EUR. Run the example through the installed package:

```sh
/path/to/wheel-env/bin/python examples/ore_fixed_historical.py historical.xml ordinary.xml \
  --start 2016-12-30 --end 2017-01-17 \
  --available-at 2017-01-18T12:00:00Z --cutoff 2019-12-30T23:00:00Z
```
