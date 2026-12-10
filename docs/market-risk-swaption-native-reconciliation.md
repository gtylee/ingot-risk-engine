# SensiSmile swaption native reconciliation

The source was the staged, unmodified MarketRisk `SensiSmile` case, with the
pinned ORE executable built from Engine commit
`bf423b2bfe863914618ff8062a28c58038a0d0ab`.

## Native conventions

- `curveconfig.xml` selects a normal `Dimension=Smile` cube with flat
  extrapolation, option tenors `6M,1Y,10Y`, swap tenors `2Y,5Y`, and strike
  spreads `-0.02,-0.01,0.01,0.02`. ORE inserts the ATM spread `0.0`.
- Market quote IDs use `SWAPTION/RATE_NVOL`. The quote values are absolute
  normal volatility levels. ORE subtracts the ATM matrix volatility to form
  the smile spread (`OREData/ored/marketdata/genericyieldvolcurve.cpp`).
- `SwaptionVolCube2` interpolates smile spreads bilinearly in option time and
  swap length, then linearly in strike spread; flat extrapolation is enabled
  (`QuantExt/qle/termstructures/swaptionvolcube2.cpp`). Strike coordinates
  are offsets from the cube's forward swap rate.
- The full-surface sensitivity uses relative shifts of `0.01` and strike
  spreads `-0.02,-0.01,0,0.01,0.02`. ORE samples a simulated vol grid, applies
  the relative shift at each grid node, rebuilds the surface, then reprices.
  The native key index is
  `expiry * term_count * strike_count + term * strike_count + strike`
  (`OREAnalytics/orea/scenario/sensitivityscenariogenerator.cpp`).

## Divergence and result

The first implementation stored ATM volatility as the base for every strike
factor and scaled the contract-interpolated volatility. This under-bumped a
non-ATM node: the raw candidate for 1Y/10Y/−1% was delta/gamma
`1104.07/0.12466`, while pinned ORE reported `1287.39/0.17`.

The adapter now stores each source volatility at its own spread node, applies
the relative shift on the simulation expiry/term/strike grid, and interpolates
the changed grid using adjusted surface expiry dates. On the same raw input,
the latest candidate rows are:

| Factor | Candidate delta / gamma | Pinned ORE delta / gamma |
| --- | ---: | ---: |
| 1Y/10Y/−1% | 1290.71 / 0.17036 | 1287.39 / 0.17 |
| 1Y/10Y/ATM | 4187.04 / 1.79234 | 4189.76 / 1.80 |
| 5Y/10Y/−1% | 20.08 / 0.00004 | 20.03 / 0.00 |
| 5Y/10Y/ATM | 65.98 / 0.00045 | 66.02 / 0.00 |

Native NPV is `418059.295912 EUR`; raw-market candidate NPV is
`418006.920963 EUR`. The remaining 1Y/10Y/−1% delta difference is `3.32 EUR`
(about `0.26%`); no correction or fitted tolerance was applied. The candidate
sensitivity base is `417442.810835 EUR` versus native `417384.56 EUR`, so the
first remaining absolute valuation difference is visible in the base scenario
before the factor bump.

The selected public portfolio contains two `EquityOption` trades as well as
the swaption. The combined dispatcher retains its source-product guard and
does not skip the equity adapter for this portfolio. The ordinary report
dispatcher prerequisite was cherry-picked from `88d83e3f39fc4131447cc0f890e5f62493de94f9`
as commit `d68e4e4e62c7ab716414d63ad03d351ec49a4971`.
