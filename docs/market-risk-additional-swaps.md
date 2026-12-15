# Original market risk: cross-currency and basis swaps

The source-driven adapters bind the same typed simulated discount/projection
nodes and configured FX spot shocks as the original rates/FX risk scope. The
valuation kernels consume the source portfolio schedules, historical fixings,
calendar and index conventions; they do not read native output files.

A fresh independent ORE 1.8.15.0 sensitivity run used a selected subset of the
original `MarketRisk` portfolio, the unchanged raw market inputs and sensitivity
configuration, on 2016-02-05. It completed successfully in 4.07s. These are
reporting-currency results, compared at native CSV precision:

| Trade | INGOT base NPV | Native base NPV | Native raw sensitivity rows |
|---|---:|---:|---:|
| CC_SWAP_EUR_USD | 402,556.81 | 402,556.81 | 87 |
| SWAP_1M_OIS_EUR | -305,682.07 | -305,682.07 | 106 |
| SWAP_1M_OIS_EUR_OISLEGBPS | 10,102.12 | 10,102.12 | 9 |

All matching raw delta/gamma rows are tested against the saved independently
produced native reference, with cent-level currency reporting tolerance; missing
native rows below rounding are distinguished from material coverage. The
original source config does not declare the SIFMA index in the simulated
market; native emits no raw sensitivities for the SIFMA trade, so it is
explicitly excluded rather than counted as a success. The FX-reset cross-
currency swap needs an additional configured USD six-month projection curve;
its absence in the default narrow rates/FX risk scope is reported explicitly.

For an overnight leg configured `IsInArrears=false`, the overnight observation
period is the previous coupon interval, not the current coupon accrual interval,
following QuantExt's overnight leg construction. The implementation separates
these intervals and uses daily historical fixings for the known prefix and
conditional discount ratios for the future suffix. Constant gearing is applied
at coupon valuation, including the source spread-leg BPS case.

The source cross-currency adapter resolves joint calendars via the existing
schedule implementation rather than permitting a single calendar family. The
market risk adapter preserves coupon/principal signs and the two currencies'
actual reporting-spot conversion. Par-risk projection uses the existing aligned
source Jacobian; this is not whole-portfolio/native report parity.

## Resettable cross-currency swap: full configured projection closure

The optional aligned risk scope resolves the source's six-month USD index;
its deposit/FRA short end and compounded three-month receive-leg tenor basis
are bootstrapped against the configured receive projection and discount
curves. This is a generic curve recipe, not a saved curve or case-specific
approximation. The six sampled raw source discount factors agree with fresh
native to at most 2.11e-13, and all sixteen selected base par rates agree to the
native twelve-decimal reporting precision. The original USD reset-leg coupon
rates agree with independent native cashflow evidence to 5e-11.

The native scenario market keeps settlement-lag spot quotes. QuantExt's dated
FX fixing forecast includes both the fixing value-date and the reference
settlement-date discount ratio. Omitting the latter gives material short-end
sensitivities even if other curve risk is correct. With the exact configured
ratio, the original resettable CCS base NPV is -19,562,823.23 EUR, matching
native reporting precision; all 144 additional native raw sensitivities
(base, delta, gamma and their converted trade-currency equivalents) reconcile
within half a cent. Both CCS trades now have 231 independently compared rows.


## Unchanged original SIFMA sensitivity: source-ineligible, not zero risk

An independent native run on the complete, unchanged pinned raw original
24-trade portfolio (`bf423b2bfe863914618ff8062a28c58038a0d0ab`), preserving
all configured analytics, completed with exit code 0 in 9.67 seconds. It
establishes that SIFMA's exclusion from sensitivity is a source configuration
failure rather than a difference in the sensitivity arithmetic.

* Original today’s market maps `USD-SIFMA` to `Yield/USD/USDBMA`. Native
  deterministic `npv.csv` therefore includes `SWAP_SIFMA`: USD
  −14,207.676550, EUR −12,547.215670.
* The original simulation market's `Indices` omits `USD-SIFMA`, and the
  sensitivity `IndexCurves` omits its shift and par-conversion recipes.
* Pinned `OREAnalytics/orea/scenario/scenariosimmarketparameters.cpp`
  reads the configured index list through `setIndices` (line 766).
  `scenariosimmarket.cpp` builds index objects only for the named parameters
  (IndexCurve case at line 494). Today's-market availability alone does not
  create a simulation-market index.
* Native structured log: error building `SWAP_SIFMA` for sensi analysis,
  missing object `USD-SIFMA` of type ibor index in `xois_eur` or `default`.
  There are **zero** SIFMA trade rows in `sensitivity.csv`,
  `parsensitivity.csv`, and `scenario.csv`, and zero SIFMA index
  rows in `sensitivity_config.csv`.

INGOT's existing adapter checks the declared simulation indices before
pricing, retains an explicit excluded-trade reason, and does not invent
rate nodes, projections or zero-valued sensitivity rows. This is the
correct original-source behavior. It does not establish support for a
different portfolio with an explicitly configured SIFMA simulation/index
shift and native BMA par-helper recipe; that remains a separate feature.
The opt-in fresh native regression
`test_original_source_sifma_has_pricing_but_no_native_sensitivity`
archives the original pinned raw inputs, verifies they were unmodified,
and reproduces this boundary.

## Independent foreign discounts and multiple FX risk pairs

The aligned rates/FX lane no longer assumes exactly one foreign currency or
one cross-currency discount curve. The raw quote closure builds each selected
independent FX-forward/basis curve on its named dependencies, verifies the
corresponding configured FX spot risk node, retains per-curve helper evidence,
and then constructs a common simulated risk market. Resettable flat-leg and
constant-notional foreign basis calibrations retain separate source recipes.
The latter reuses the existing nonresettable curve engine. Ordinary tenor
basis projection curves can bootstrap either pay or receive projection from
native term-index frequency and spread direction, including a blank source
projection ID (the curve being built). Native defaults in
`TenorBasisSwapConvention::build` are honoured without inventing a currency
rule: receive frequency = its index tenor, spread on receive, outside-spread
compounding; unsupported nondefault pay frequency is rejected. Raw basis
quote tenor order does not choose the spread leg; both tenor identities
must match the declared convention.

The constant-notional XBS par instrument uses the native backward schedules,
principal exchanges, today's fixing policy, and latest relevant coupon
fixing-end date in addition to maturity. Its fair spread is computed with
local unit-notional legs: the source instantaneous spot makes the normalised
notionals equal in reporting currency, cancelling the common scale from the
spread equation. This is distinct from the resettable par formula and
preserves the coupled rate Jacobian across all selected currencies.

A new opt-in fresh source test retains the original MarketRisk pricing,
simulation, sensitivity and helper configurations, but uses three original
EUR/USD products and two new contracts: a GBP 7-year IRS (4m notional,
1.7% fixed, original explicit coupon fixing lag retained) and an EUR/GBP
forward (EUR 3.8m vs GBP 3.1m, 15 July 2024). The source selects EUR's
collateral curve, USD's resettable FX/basis foreign discount and GBP's
constant-notional FX/basis foreign discount. Native and INGOT run on
separate identical input-only trees; source hashes are unchanged. The
actual user-facing INGOT XML CLI publishes the risk reports. Native prices
all five contracts. The results at native report precision:

| Output | Independent comparison |
|---|---|
| Raw sensitivity | 120/120 matching rows |
| Coupled par sensitivity | 137/137 matching rows |
| Scenario NPV | 1,907/1,907 matching rows |
| Base and bumped par quote | 144/144 matching rows |
| Selected risk factors | 146/146 matching node config rows (2 FX spots, 144 rates) |
| Jacobian | 1,782 nonzero keys; max absolute difference 4.00e-12 |
| Inverse Jacobian | Max absolute difference 1.18e-9 over the union of sparse keys |

For example, GBP IRS sensitivity-market base NPV is EUR 149,550.64
(native GBP 121,425.85); EUR/GBP forward base NPV is EUR 147,355.51, and
its GBPEUR spot delta EUR -35,738.09. All agree at native report precision.
Measured independent executable runs took 11.32 seconds (INGOT) and
3.34 seconds (ORE). At this recorded checkpoint the INGOT CLI returned partial status (255):
all requested trade risk rows in this slice reconcile, but ordinary
NPV/cashflow publication and unrelated configured asset factors are still
explicitly deferred. The later ordinary dispatcher has broader core-report
coverage; see [current scope](current-status.md). This comparison does not
establish full MarketRisk CLI parity,
three-currency option or credit risk, arbitrary triangulated non-reporting
FX crosses, coupled/cyclic cross-currency target-curve dependency graphs,
or every tenor-basis or resettable convention.

Run the test with `INGOT_NATIVE_ORACLE=1 pytest
 tests/integration/novel_multicurrency/test_three_currency_risk.py -q`.

### Selected resettable discount-role correction

The USD resettable CCS source route now binds the configured foreign discount
curve explicitly through the selected FX-forward and basis segments. On the
named BFRR case, both `Yield/USD/USD-IN-EUR` and
`Yield/EUR/EUR-IN-USD` reproduce all 37 native calibration pillars, with
maximum discount-factor difference below 5e-9. The ordinary public CLI also
matches the native forward exactly and the FX option within USD 0.000022.
This corrects the selected-curve role on that source and confirms the bounded
curve/ordinary-price route; the source's requested simulation and portfolio
details remain unsupported, so this is not full XVA or portfolio parity.
The opt-in check is `tests/integration/test_bfrr_source_role_parity.py` and
requires the raw `Input` and independent native `Output` directories.

## Source-backed sensitivity configuration

The combined MarketRisk adapter can publish configuration rows from the
selected simulation and sensitivity market axes independently of supported
trade valuation. The fixture in
`tests/integration/test_native_market_risk_combined.py` compares the complete
configuration key inventory against a fresh run of pinned native ORE:
436 keys, with every reported field equal at native CSV precision.

Credit-volatility, base-correlation and security-spread configuration rows
are not evidence of corresponding scenario P&L support. The broad request
remains partial. Source-negative controls omit rows whose selected inputs
are missing instead of synthesizing fallback quotes.
