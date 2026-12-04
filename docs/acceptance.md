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
EUR/GBP/USD spots. Native ORE prices all six. The INGOT comparison currently
fails: the 1Y NPV differs by 0.40471 USD (candidate 37.333997, native 36.929287)
against a 5e-7 tolerance. The FX result is therefore not accepted. The raw
inputs, convention configuration and report conventions are retained so this
mismatch can be diagnosed against reproducible fresh runs.

`compile_cashflow_specs()` now builds contractual schedules without reading
market quotes. `evaluate_cashflows()` applies fixings, forward and discount
curves, and FX conversion. `compile_cashflows()` remains the compatibility
entry point. QuantLib's evaluation date is restored in a `finally` block.
