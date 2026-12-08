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
