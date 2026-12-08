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
