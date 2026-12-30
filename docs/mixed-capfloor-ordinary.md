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

## Shared active CSA XVA witness

The pricing cases above request **NPV and cashflows only**. A separate
fresh-native regression puts the EUR long cap, EUR short floor and smaller
USD IRS under the same active EUR cash agreement on the ordinary calibrated
Exposure path, with the Exposure example's `xois_eur` pricing/simulation
market rather than the separate pricing book's `collateral_inccy` selection.
It uses a symmetric two-week MPOR, directional EUR thresholds
of 10,000/14,000 and MTAs of 1,250/2,250, daily bilateral margin, and own
credit for a non-zero DVA. The shared market and simulation quote files
come from the pinned source, not from native outputs. A second pair reverses
the raw portfolio order.

On eight common paths (seed 547; 81 future dates), all 1,947 printed trade
cube cells and 649 collateralised net cube cells match by key, alongside
all four exposure profiles, NPV and the complete XVA report. The simulated
net exposure has both positive and negative paths before, at and after the
5 August 2016 cap fixing and differs from the corresponding sum of trade
marks by more than EUR 10,000 on at least one path on each of those three
dates. Net CVA/DVA is EUR 257.46/215.48, versus sums of standalone
CVA/DVA of EUR 1,164.97/1,308.13. Reversing the trade order leaves the
compared results unchanged. This is a test of economic scope already
supported by the engine; no valuation changes were needed.

`INGOT_NATIVE_ORACLE=1 pytest -q tests/integration/novel_multicurrency/test_mixed_capfloor_xva.py::test_eur_capfloor_foreign_irs_share_active_csa_across_fixing`
recreates both independent comparisons from the pinned source. Set
`INGOT_TEST_MIXED_WHEEL_SITE` to a wheel installation target to run the
candidate subprocesses against the installed package instead of the checkout.
The receipt confirms core analytics and active CSA reports; supplemental
today's-market calibration remains deferred. This witness is limited to these
term optionlets, source-selected static normal volatility and EUR reporting
on the symmetric active CSA route. It does not establish generic cap/floor
XVA, arbitrary collateral currencies, paired ActualDate or cross-platform
native parity.
