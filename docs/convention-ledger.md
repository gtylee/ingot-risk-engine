# Convention and Evidence Ledger

This note separates implementation references from native ORE acceptance evidence. The PythonORE checkout below is an implementation reference, while native ORE results are the acceptance oracle. The two have different cap/floor stripping algorithms; agreement with PythonORE alone is not native parity.

## PythonORE implementation references

Exact implementation reference: [PythonORE checkout at e2dff507c](file:///private/tmp/pythonorerunner-input-only-fx) (commit `e2dff507ce68d30a8f23aa067f4a7112270bf635`). Its [`_stripped_optionlet_surface`](file:///private/tmp/pythonorerunner-input-only-fx/src/pythonore/runtime/lgm/products/capfloor_market.py#L395) uses QuantLib `OptionletStripper1` and `StrippedOptionletAdapter`; [`_stripped_optionlet_volatility`](file:///private/tmp/pythonorerunner-input-only-fx/src/pythonore/runtime/lgm/products/capfloor_market.py#L521) applies Kruger cubic interpolation. The same module's [`_market_capfloor_terms`](file:///private/tmp/pythonorerunner-input-only-fx/src/pythonore/runtime/lgm/products/capfloor_market.py#L586) and [`market_capfloor_t0_value`](file:///private/tmp/pythonorerunner-input-only-fx/src/pythonore/runtime/lgm/products/capfloor_market.py#L831) are useful product/valuation references. That implementation is not the configured native `OptionletVolatilities` Linear/Linear algorithm described below.

The pin's regression references include [`tests/test_lgm_ir_options.py`](file:///private/tmp/pythonorerunner-input-only-fx/tests/test_lgm_ir_options.py) and [`tests/test_benchmark_ore_ir_options.py`](file:///private/tmp/pythonorerunner-input-only-fx/tests/test_benchmark_ore_ir_options.py). They provide PythonORE regression coverage, not proof of parity for this INGOT fixture.

## Native ORE convention references

The local native examples document the OIS conventions used in the acceptance fixtures:

- [`Example 4 curve configuration`](../../Engine/Examples/ORE-Python/Notebooks/Example_4/Input/curveconfig.xml) and [`Example 4 conventions`](../../Engine/Examples/ORE-Python/Notebooks/Example_4/Input/conventions.xml) show OIS helper recipes and index conventions.
- [`ORE-API conventions`](../../Engine/Examples/ORE-API/Input/conventions.xml) includes the EUR-EONIA, GBP-SONIA, and USD-FedFunds convention definitions. OIS helper settings consumed by INGOT include spot lag, fixed day count and frequency, payment lag/convention, schedule rule, and EOM.
- INGOT's [`EUR OIS fixture`](../tests/fixtures/eur_ois_bootstrap/Input/curveconfig.xml) uses a 0D overnight deposit plus `IR_SWAP/RATE/EUR/2D/1D/<tenor>` OIS quotes. [`GBP/USD OIS fixture`](../tests/fixtures/gbp_usd_ois_bootstrap/Input/curveconfig.xml) uses `IR_SWAP/RATE/GBP/0D/1D/<tenor>` and `IR_SWAP/RATE/USD/2D/1D/<tenor>`.

## Native oracle diagnostics

For `eur_cap_floor`, native ORE builds a `QuantExt::PiecewiseOptionletStripper<Linear>` and `StrippedOptionletAdapter<Linear,Linear>` (`Engine/OREData/ored/marketdata/capfloorvolcurve.cpp:372-414`). Its `CapFloorHelper` bootstraps each configured cap tenor/strike using a moving, automatic cap-or-floor helper, excludes the first caplet, has no EOM adjustment, and pillars on the last coupon fixing date (`QuantExt/qle/termstructures/piecewiseoptionletstripper.hpp:125-185`, `capfloorhelper.hpp:72-78`, `capfloorhelper.cpp:78-154`). It solves normal optionlet vols from Bachelier flat term-vol quote prices, with linear time interpolation and flat extrapolation before the first pillar, then samples at the dense optionlet fixing dates (`optionletcurve.hpp:248-252`, `optionletstripper.cpp:174-181`). INGOT ports this configured construction. The spot date is the index's zero-forward value date, not the valuation date; this aligns the helper fixing and pillar schedule with native ORE.

These are fresh native ORE comparisons over isolated raw fixture copies, not PythonORE implementation tests:

- [`eur_ois_bootstrap.json`](../tests/oracle_records/eur_ois_bootstrap.json): PASS. Native ORE and INGOT agree within the declared report tolerances.
- [`gbp_usd_ois_bootstrap.json`](../tests/oracle_records/gbp_usd_ois_bootstrap.json): PASS for all six GBP/USD forwards and three maturities, within declared tolerances.
- [`eur_cap_floor.json`](../tests/oracle_records/eur_cap_floor.json): PASS after native-construction port. The comparator checks exact report schemas and keyed rows across all 12 cashflows, including optionlet volatility and local/base PV. Flow PV columns use an explicit fixture-scoped `2e-7` absolute tolerance (measured maximum `1.80e-7`); NPV remains at `5e-7` and other fields retain their existing tolerances. The local runtime uses QuantLib 1.44 and native ORE links 1.41. The exact-knot, between-knot, and helper quote-repricing checks are covered by unit tests and runtime guards.

Accepted native results establish parity for the recorded fixtures and quote/convention shapes only. They do not validate unsupported helper types, broader curve families, or XVA/scenario behavior.
