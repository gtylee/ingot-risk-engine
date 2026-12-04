# Initial acceptance — 4 Dec 2026

Independent native ORE and INGOT executions in separate raw-input-only case copies: PASS. The 20-year EUR fixed/float swap has NPV EUR 1,335.214177 in native ORE versus INGOT internal EUR 1,335.2141766389686, exact to the native printed precision. One NPV row and all 60 cashflow rows passed the strict column schema, key/multiplicity and numeric field tolerances. Maximum internal comparison discrepancies included NPV 3.61e-7, cashflow PV 1.02e-9, discount factor 4.92e-11. The raw fixture has no reference outputs.

`INGOT_NATIVE_ORACLE=1 python -m pytest -q` passed 28 tests, including the native oracle, on Python 3.12 / QuantLib 1.44 and in a fresh local editable-install environment using Python 3.13 / QuantLib 1.38. Hosted CI configuration is present but has not yet run. Both native and INGOT commands are recorded by the comparator alongside file and binary hashes. This is one bounded pricing case, not broad parity or simulation/XVA support.

## Second-slice integration checkpoint — 4 Dec 2026

The existing EUR acceptance fixture now explicitly selects its declared
`default` market configuration (the previous `libor` selector did not exist).
Fresh native ORE 1.8.15 and INGOT runs still pass for its NPV and all 60
cashflows. Unit coverage passes for typed deliverable FX valuation and mixed
portfolio domain validation. The market compiler currently requires explicit
currency discount curves and base-currency FX spots from raw market data.

`tests/fixtures/multi_swap` now contains three EUR swaps covering payer,
receiver, varied maturity and a floating spread. Its fresh native ORE 1.8.15
NPV report passes the exact schema/key comparison and numeric tolerances; the
largest NPV difference is 2.30e-7.

`tests/fixtures/fx_gbp_usd` contains six NPV-only trades, both buy/sell
directions at 1Y, 2Y and 5Y, with synthetic direct-zero USD inputs and explicit
EUR/GBP/USD spots. Fresh native ORE 1.8.15 and INGOT report comparisons pass all
six rows, exact fields and numeric tolerances. Maximum absolute differences
were 4.04e-7 for NPV, 3.49e-7 for NPV(Base), and 4.61e-5 for Notional(Base).
The market compiler now rolls settlement-date FX spots back to the valuation
date using the selected currency discount curves.

`compile_cashflow_specs()` now builds contractual schedules without reading
market quotes. `evaluate_cashflows()` applies fixings, forward and discount
curves, and FX conversion. `compile_cashflows()` remains the compatibility
entry point. QuantLib's evaluation date is restored in a `finally` block.

## Calibrated-market milestone — 4 Dec 2026

The clean-room oracle matrix now includes raw-only non-flat EUR OIS and GBP/USD
overnight deposit/OIS curves, plus the preserved EUR swap, three-swap portfolio,
and six GBP/USD forward cases. All five linear-instrument cases pass fresh
native comparisons with the existing strict schema/key checks and unchanged
tolerances. The GBP/USD OIS NPV maximum residual is 4.93e-7; its largest
`Notional(Base)` residual is 0.00314 against the explicit 0.005 tolerance.
Provenance is recorded in the corresponding `tests/oracle_records/*.json`
files. These OIS helpers follow the installed ORE curve conventions; the
requested PythonORE source commit `e2dff507c` is unavailable in the local
checkout, so no exact source-port claim is made.

`eur_cap_floor` is raw-only and now exercises EUR 6M normal cap/floor stripping,
as-of fixing synthesis, schedule separation, analytic optionlet valuation, and
all 12 native cashflow rows. Its native comparison is currently **FAIL** and
must not be treated as accepted parity: native ORE reports cap/floor NPVs
53,347.418629 / 33,057.417417 while INGOT reports 53,154.542174 /
32,807.689368. Maximum optionlet-volatility residuals are 3.67e-5 for the cap
and 5.28e-5 for the floor. Tolerances were not widened. The native executable
links QuantLib 1.41 while the approved Python environment uses QuantLib 1.44;
this version difference is a possible contributor, not a proven sole cause.
See the per-field failure record at
`tests/oracle_records/eur_cap_floor.json`. Cap/floor optionlet-parity remains
an open acceptance gap.

The scenario-market API remains design-only in
[`scenario-market-interface.md`](scenario-market-interface.md); no scenario,
LGM, exposure, or XVA behavior is claimed.
