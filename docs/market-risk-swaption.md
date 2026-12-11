# Original MarketRisk European swaption risk

The normal ATM adapter `reprice_market_risk_swaptions(ore_xml, aligned=...)`
uses the selected raw ORE pricing engines, portfolio, market roles, curve and
volatility quotes, simulation and sensitivity definitions. It resolves the
named fixed/Ibor schedules and dated premium, reuses the generic
Black/Bachelier multi-leg product valuation, and applies the aligned
discount/projection risk scenarios and rate par Jacobian. Its result contains
pricing-market NPVs separately from sensitivity-market base NPVs.

The simulation case samples the selected normal volatility matrix by option
and swap tenor, then reconstructs it with the source calendar, business-day
convention, day counter and extrapolation. Sensitivity bucket times use
the unadjusted as-of plus periods, as in ORE's
`SensitivityScenarioGenerator::generateGenericYieldVolScenarios`.
Relative shifts multiply the base vol by a rectangular product of linear
expiry and term hats before the matrix interpolates. A nonzero move remains
a real semantic shift even if ORE cannot display the shift size because a
requested expiry is not in the simulated grid; `reported_shift_overrides`
preserves that native CSV zero-sentinel convention without zeroing risk.

Independent native evidence: fresh ORE run on the original unmodified
SWAPTION trade isolated from the other portfolio trades:

| Metric | INGOT | Native ORE |
|---|---:|---:|
| Pricing-market NPV | −3,090,531.675961224 | −3,090,531.675961 |
| Sensitivity base NPV | −3,096,135.780455808 | −3,096,135.78 |
| 10Y/10Y normal vol delta | −3,697.793573 | −3,697.79 |
| 10Y/10Y normal vol gamma | −65.518753 | −65.52 |

All 37 native published zero-risk rows reconcile to cent rounding (largest
delta difference 0.004111, gamma/cross 0.004951), 622 published scenario NPVs
(max 0.004670), and 29 published par risk rows (max 0.004684). The native
run completed in 2.97 seconds. INGOT did not read native outputs to price.

Scope of this original comparison: European physical full exercise,
same-date notice and settlement, fixed/Ibor legs, matching configured normal
ATM matrices, and represented aligned rate/FX axes. The later bounded normal
cash-settled SensiSmile option adapter supports full simulated
expiry/term/strike-spread shocks and ATM-only shocks retaining the initial
source smile; see the separate [native reconciliation](market-risk-swaption-native-reconciliation.md).
These cases do not establish general settlement/exercise, keyed rate
overrides, shifted-lognormal smile, extra volatility cross filters or
stochastic swaption/XVA parity.

Run the selective fresh regression with:

```sh
INGOT_NATIVE_ORACLE=1 python -m pytest tests/integration/test_native_market_risk_swaption.py -q
```

The test copies original raw inputs to separate INGOT and native scratch
trees. The native tree retains only the original swaption for fast reference
generation; neither native outputs nor saved expected results enter the
INGOT tree.
