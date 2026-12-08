# Initial acceptance — 4 Dec 2026

> **Checkpoint evidence.** This note preserves the recorded scope, results and limitations of its stated implementation revision; later work may have superseded individual blockers. See [current status](current-status.md) for today’s supported scopes.

Independent native ORE and INGOT executions in separate raw-input-only case copies: PASS. The 20-year EUR fixed/float swap has NPV EUR 1,335.214177 in native ORE versus INGOT internal EUR 1,335.2141766389686, exact to the native printed precision. One NPV row and all 60 cashflow rows passed the strict column schema, key/multiplicity and numeric field tolerances. Maximum internal comparison discrepancies included NPV 3.61e-7, cashflow PV 1.02e-9, discount factor 4.92e-11. The raw fixture has no reference outputs.

`INGOT_NATIVE_ORACLE=1 python -m pytest -q` passed 28 tests, including the native oracle, on Python 3.12 / QuantLib 1.44 and in a fresh local editable-install environment using Python 3.13 / QuantLib 1.38. Hosted CI configuration is present but has not yet run. Both native and INGOT commands are recorded by the comparator alongside file and binary hashes. This is one bounded pricing case, not broad parity or simulation/XVA support.

## Second-slice integration checkpoint — 4 Dec 2026

The existing EUR acceptance fixture now explicitly selects its declared
`default` market configuration. The pinned ORE engine also resolves the original
`libor` selector through its fallback to `default`; the fixture change avoided
an INGOT parser limitation.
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
market quotes. `evaluate_cashflows()` consumes a prebuilt typed market.
`compile_source_cashflows()` is the source adapter convenience path. QuantLib's
evaluation date is restored in a `finally` block.

## Calibrated-market milestone — 4 Dec 2026

The clean-room oracle matrix now includes raw-only non-flat EUR OIS and GBP/USD
overnight deposit/OIS curves, plus the preserved EUR swap, three-swap portfolio,
and six GBP/USD forward cases. All five linear-instrument cases pass fresh
native comparisons with the existing strict schema/key checks and unchanged
tolerances. The GBP/USD OIS NPV maximum residual is 4.93e-7; its largest
`Notional(Base)` residual is 0.00314 against the explicit 0.005 tolerance.
Provenance is recorded in the corresponding `tests/oracle_records/*.json`
files. These OIS helpers follow the installed ORE curve conventions. The
PythonORE checkout at `e2dff507c` is an implementation reference; it is not
the native ORE oracle.

`eur_cap_floor` is raw-only and exercises EUR 6M normal cap/floor stripping,
as-of fixing synthesis, schedule separation, analytic optionlet valuation, and
all 12 native cashflow rows. The implementation ports native ORE's configured
`PiecewiseOptionletStripper<Linear>` helper bootstrap, including the index
zero-forward spot date, first-caplet exclusion, automatic cap/floor selection,
normal quote repricing, and linear time/strike interpolation. Fresh native
comparison passes with exact schemas and keys. All reported schedules,
coupons, amounts, and optionlet volatilities are within existing tolerances;
the maximum flow PV residual is 1.80e-7. Only cap/floor flow `PresentValue` and
`PresentValue(Base)` use a fixture-scoped 2e-7 absolute tolerance, reflecting
the measured residual between native QuantLib 1.41 and local QuantLib 1.44.
NPV tolerance remains 5e-7; no global tolerances changed. Provenance is at
`tests/oracle_records/eur_cap_floor.json`.

This dated deterministic acceptance record does not cover scenario, LGM,
exposure, or XVA behavior. The repository now has narrow factor simulation,
single-swap path valuation and pure exposure kernels, documented separately in
[`architecture.md`](architecture.md); they have no native pathwise parity claim.
