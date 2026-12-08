# Mixed cap/floor and foreign IRS: ordinary pricing evidence

The novel multi-currency test assembles a new cap, short floor and foreign
USD IRS from the pinned native ORE input templates. It uses changed notionals,
strikes, maturity, direction and netting assignments, genuine shared source
market quotes/conventions, and the ordinary native pricing engine rather than
a sensitivity engine or reference outputs. Two independent raw-only CLI pairs
are run with EUR and GBP reporting currencies; each native and INGOT raw tree
is verified identical before and after execution.

## Source conventions closed

- A normal, absolute-strike, bicubic term-volatility configuration (the native
  defaults when `InterpolateOn` / `InterpolationMethod` are absent) is no
  longer treated as a linear optionlet configuration. The ordinary builder
  uses INGOT's shared index-tenor cubic term-vol stripper and helper quote
  repricing guard. The previously supported explicit linear optionlet route
  is unchanged. Only the explicitly bound same discount-curve stripping
  role, supported interpolation settings and in-grid optionlet queries are
  covered here. Missing/ambiguous roles, unsupported configurations or
  missing quotes still fail closed.
- Source curve and trade coupon settings are separate. Native ordinary
  Bachelier coupon pricing forecasts today's absent fixing under the trade
  coupon convention (zero option time value); genuinely missing past fixings
  still reject. The forecast dates respect both index and coupon fixing lag.
  The source volatility day-count clock determines the Bachelier variance.
- Native cashflow notionals carry the long/short sign. Local PV, base NPV,
  base notional and base cashflow PV all share the same explicitly selected
  direct/inverse as-of FX conversion, including the short floor.

## Independent source comparison

On the pinned ORE source revision `bf423b2bfe863914618ff8062a28c58038a0d0ab`,
ordinary NPV and 70 cashflow keys (including cap/floor strikes, volatilities,
first-fixing semantics and signed notionals) agree for each reporting base.

| Trade | Native local NPV | Native EUR NPV | Native GBP NPV |
|---|---:|---:|---:|
| Long EUR cap | 5,872.891007 EUR | 5,872.891007 | 4,768.423378 |
| Short EUR floor | -42,566.929638 EUR | -42,566.929638 | -34,561.707716 |
| USD IRS | 500,200.744358 USD | 441,741.941099 | 358,667.068172 |

Across both books, maximum printed local/base NPV difference is 4.41e-7
monetary units; maximum cashflow PV difference 1.46e-7, and maximum fixing
and volatility differences 4.95e-11. Native displays certain fields at ten
decimal places while ordinary INGOT uses significant digits; these are
numerical comparisons, not a claim of byte-identical formatting. Both
CLI exits are successful. The native forecast for the first optionlet's
same-day missing EUR6M fixing is 0.000246, independently matched by the
source forward projection. The first short-floor notional is -1,850,000.

Reproduce with `INGOT_NATIVE_ORACLE=1 pytest -q tests/integration/novel_multicurrency/test_portfolios.py::test_capfloor_and_foreign_swap_book`
from the checkout, using an available pinned native executable/source tree.

## Scope boundary

These two books request **NPV and cashflows only**. No simulation or XVA
analytics, calibrated mixed-product paths, collateral, or exposure reports
are claimed. The existing original Exposure cap/floor pathway is a distinct
USD3M/source-selected static-volatility scope. General mixed-product XVA
requires shared calibrated path ownership and configured per-index surfaces,
including any distinct stripping-discount role, decay convention, common
reporting-numeraire conversion and native aggregate/netting evidence.
