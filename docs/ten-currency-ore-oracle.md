# Ten currencies: independent ORE evidence, scoped carefully

The source fixture is synthetic historical-style market data for
2020-02-10, not live or observed market quotes. It covers CAD, USD, EUR,
GBP, CHF, JPY, AUD, NZD, SGD and HKD. The raw calibration fixture contains
two yield curves per currency, a named local term index and explicit
FX settlement conventions. Native ORE independently checks 170
calibration-pillar DFs and 2,418 helper payment DFs within its report
rounding. No source native marks are used as the candidate input for
ordinary calibration, deterministic valuation or native stochastic generation.

The complementary oracle tests ten local term swaps and nine FX forwards.
It stages the **same raw input directory** into separate native ORE and
INGOT workspaces. Ten fixed, uncalibrated IR coefficients and nine FX
coefficients, a positive-definite 19-factor correlation matrix, two
inactive-CSA credit netting sets and explicit static hazards come from the
authored source inputs. One unused ATM swaption and FX volatility quote per
model component and explicit CMS index bases are required by ORE's native
model builder even when coefficients are fixed.

## What has been independently demonstrated

| Gate | Evidence |
|---|---|
| Contractual valuation | All 134 signed coupon / FX-leg cashflow dates and keys match fresh ORE. Maximum CAD PV difference ~4.8e-10. |
| Native Python time-zero portfolio marks | All 19 reporting-currency NPVs match the independent native ORE ordinary pricing report, max CAD4.67e-7. |
| Same **external market** path revaluation | At 64 paths, 10 future dates and 19 trades, 12,160 revalued marks agree in mean absolute CAD terms to 0.00471; all products except the first-observation JPY IRS residual have max error <0.026 CAD. |
| External stored-cube postprocessing | Separate test nets native stored deflated marks by legal set, computes exposure/PFE and static CVA/DVA, and reconciles native reports at their precision. |
| Independent native stochastic run | Same raw curves, contracts, frozen coefficients, calibrated-market FX settlement normalisation and hazards; independent exact fixing/payment event grid, not ORE's interval pseudo-fixing path grid. |

The external-market revaluation path is a separate test-only importer.
It reads ORE's scenario export conditional discount/projection curve knots
and full-precision aggregation data (index observations, FX and
numeraire). It never consumes native trade marks to produce candidate
marks. It uses source-selected curve interpolation clocks (not the
coupon's index accrual clock), the raw source contract/period compiler,
and explicitly reproduces ORE's coarse-grid interval fixing convention
from its aggregation observations. FX spot-settlement quotes are rolled
to same-day conversion using the selected spot lag and conditional curve
discounts. The scenario dump is rounded to eight decimals; native marks
are stored in float32. The identified first-observation JPY IRS residual
max CAD0.622 is **not** asserted to be rounding; it is confined to the
pre-fixing forecast for a Japan holiday-sensitive first coupon. All later
JPY dates agree within CAD0.025. No fitted adjustment is applied.

Downstream exposure/CVA is verified separately using native's stored
deflated marks (not evidence of a second independent stochastic valuation).
The source-bound typed run does not consume native market paths or
native marks.

## 2,048-path comparison on the same quarterly observation dates

ORE reports ten quarterly scenario observations. INGOT's typed path
model includes the contractual fixing/payment events as well (23 dates).
For the table below, both CVA/DVA sets use the common quarterly
observations and the same constant hazard survival endpoints.

| Net | Metric (CAD) | Native ORE | INGOT independent native paths |
|---|---|---:|---:|
| CPTY_A | CVA | 202.172 | 206.654 |
| CPTY_A | DVA | 3227.291 | 3227.287 |
| CPTY_B | CVA | 8315.799 | 8316.543 |
| CPTY_B | DVA | 238.740 | 241.502 |

The largest absolute EPE gaps at the common observations were CAD1,043
and CAD1,575; PFE gaps CAD9,134 and CAD27,248. Rough combined IID-equivalent
standard-error scales for the four CVA/DVA pairs are respectively 16.5,
41.3, 152.3 and 16.4 CAD. These are descriptive variance scales, **not**
confidence intervals for Sobol quasi-Monte Carlo samples. The differing
path discretization, simulation market interpolation and fixing treatment
prevent pathwise stochastic parity claims. Runtimes in this experiment:
ORE CLI 6.48s including output, INGOT native core 0.553s, excluding source
calibration and report output; not identical-workload speed comparison.

The original ORE XML CLI composite exposure runner is still blocked by
existing guards for indexed-coupon curve mode and generic selected source
curve closure. The new scoped SwapIndex selector records nested declared
discounting bindings but does not relax these guards. The independent
deterministic and typed native stochastic runs consume the same raw
entrypoint with an explicitly selected pricing analytic scope.
This does not imply end-to-end original XML dispatch, active collateral,
additional products, stochastic credit or regulatory completeness.

Run the selective, fresh native evidence:
```sh
INGOT_NATIVE_ORACLE=1 INGOT_ORE_EXECUTABLE=/path/to/native/ore \
  python -m pytest tests/integration/novel_multicurrency/test_ten_currency_oracle.py -q
```
