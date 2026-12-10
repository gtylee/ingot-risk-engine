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

## Follow-up: raw valuation divergence and composed dispatch

On the same unmodified SensiSmile source, the native cashflow report and the
candidate raw pricing path agree on the underlying EUR swap cashflows:

| Intermediate | Pinned ORE | Candidate |
| --- | ---: | ---: |
| Fixed-leg PV | 1,781,903.373507 EUR | 1,781,903.373507 EUR |
| Floating-leg PV (payer sign) | −2,139,804.771462 EUR | −2,139,804.771462 EUR |
| EUR curve reference date | 2016-02-05 | 2016-02-05 |

The candidate's raw swap geometry is forward `1.2008534263%`, strike `1.0%`,
19Y schedule length, 1.068493 years to expiry, normal vol `0.81821615%`, and
par-yield cash annuity `169,605,754.456743 EUR`. Candidate raw NPV remains
`418,006.920963 EUR` against native `418,059.295912 EUR`. The native flow and
NPV files do not report the cash-annuity, expiry time, or swaption engine
volatility, so the remaining `−52.374949 EUR` is localized after the matched
underlying leg PVs but cannot be assigned conclusively among cash annuity,
expiry-time, and option-volatility geometry from these artifacts alone. The
sensitivity base also remains `417,442.810835 EUR` against native `417,384.56
EUR`. No tolerance or model correction was changed.

For public-dispatch validation, a temporary copy of the public
`ore_sensi.xml`/`portfolio_parsensi.xml` was reduced to rates and FX product
families (`Swap`, `Swaption`, `CapFloor`, `FxForward`, `FxOption`) and then the
two CPI/YY swaps were removed because their source helper dependency is not
proved by the current slice. The pinned ORE executable completed the public
NPV, cashflow, curves, and sensitivity analytics on that source. The Python
public CLI selected its combined source-bound rates/FX dispatch and returned
rows for 15/16 trades with 205 raw axes and 188 par axes; one trade is
unsupported because its source simulation market omits `USD-SIFMA`. This
proves the combined rates/FX path runs without invoking the absent equity
adapter, but it is a partial report, not full-portfolio parity. No equity
trades were present in this temporary portfolio.

The separate SensiSmile file remains unsuitable for public CLI validation:
it contains no FX forward for the ordinary CLI route. Calling its combined
dispatcher directly also fails because its sensitivity setup does not
provide the par-risk Jacobian required by that composition.

## BFRR raw-price test status

The product-example CSV has two same-date rows with the identical
`FX/RATE/EUR/USD` identifier (`1.03181717` and `1.02615295`). The pinned ORE
ordinary BFRR option oracle reports `128544.278579 USD`, but the isolated
candidate pricing build has no source role metadata that identifies which
duplicate spot row is authoritative. The whitespace-only parser rejects this
CSV, and selecting either row by order would be an unproved quote choice. No
ordinary-price parity assertion or parser change was added on that ambiguous
source.

## Resolution pass (2026-12-10)

The earlier residuals above are superseded by the source-defined smile-centre
and curve-clock corrections. ORE uses the configured short/long swap index
fixing as the smile cube centre. For the 19Y EUR underlying, the selected
source index gives fixing `0.012012506333030982`; the contractual swap forward
continues to determine option payoff. The surface interpolation uses adjusted
`optionDateFromTenor` dates and tenor-months divided by 12, while sensitivity
hat clocks retain the unadjusted A365 dates. Rebuilt simulation cubes use the
initial market smile centre throughout rate scenarios.

Both public SensiSmile XML entrypoints (`ore_sensismile_atm.xml` and
`ore_sensismile_surface.xml`) were run fresh with the pinned native executable
from a disposable copy of the raw native inputs. Native output is under
`/tmp/ingot-nextfx-smile-native-1210/Examples/MarketRisk/Output/SensiSmile`.
Candidate raw pricing for the surface case is `418059.295912 EUR`, matching
native; its 1Y/10Y/−1% sensitivity is delta `1287.391494 EUR` and gamma
`0.169540`, matching the native report at its displayed precision. The strict
unit regression pins these values and the `417384.56 EUR` sensitivity base.

The BFRR source parser now follows ORE CSV tokenization (comma, semicolon, tab,
and whitespace separators) and duplicate handling: the first quote for a
date/name wins, with source and kept/skipped line/value evidence retained.
The authoritative EUR/USD spot is therefore `1.03181717` (line 41186), not the
later duplicate `1.02615295` (line 49179). A strict regression checks the
first-wins value and provenance. The native ordinary BFRR oracle remains `128544.278579 USD`; direct candidate
option-price parity is still unverified. The NOK identifier is valid native
`IMM_FRA` data, and ORE's calibration report shows it used to build
`NOK-NIBOR-6M`. Candidate assembly first rejected that quote as an unsupported
key. A focused selected-product dependency probe then exposed additional
unsupported source curve recipes needed for the configured EUR/USD BFRR surface
(`IborFallback`, `FX Forward`, and special overnight deposit formats). No
malformed input was silently skipped and no flat-curve approximation is
reported as native parity.

Native ORE uses `SwaptionVolatilityConstantSpread` when simulating ATM-only
scenarios over a source cube: it shocks the ATM plane while retaining the
initial cube's source smile spread. The candidate now applies that same static
spread for ATM-only risk. Here the contractual strike's initial spread is
`0.000346142209` (cube vol `0.008182931769` minus ATM vol
`0.007836789560`). The fresh candidate base, 1Y/10Y ATM delta and gamma
are `417384.555459 EUR`, `5245.67 EUR`, and `2.81`, matching native
`417384.56 EUR`, `5245.67 EUR`, and `2.81` at report precision. The full-surface
path is unchanged and its non-ATM row regression still passes. The generic
public `ore_sensi.xml` CLI publication test passed on the fresh staged raw
source.
