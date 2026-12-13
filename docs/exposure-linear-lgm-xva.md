# Original FX, cap/floor and FRA source-bound LGM XVA

The original Exposure FX, cap/floor and FRA entry points share a mixed-asset
simulation recipe. This route evaluates their rates/FX products from the
original XML and raw market data, rather than substituting a simplified
simulation or saved native output.

## Native-path dimension contract

The source includes five IR LGM and four FX lognormal components, two equity
Black-Scholes components and one CommoditySchwartz component. The latter three
components occur *after* the IR/FX states in the pinned native
`CrossAssetModelBuilder` and each has exactly one Brownian coordinate and no
auxiliary coordinate. The retained IR/FX states are autonomous under the
specified exact LGM measure, and the lower-triangular covariance square root
preserves its leading block. Therefore the calculation only evolves the
nine rates/FX states but allocates all twelve dimensions in the original
SobolBrownianBridge Steps JoeKuoD7 stream. Reducing the random stream to nine
dimensions would not preserve native seeded paths.

The explicit opt-in projection retains the original source SHA-256 and records
the projected configuration digest and full factor order. It ignores credit
correlations for inactive credit declarations, as the native
`CorrelationMatrixBuilder::correlationMatrix(processInfo)` only resolves
active factors. Active credit, inflation, unsupported component shapes and
nonzero correlations involving trailing components fail closed in this
bounded route. The default mixed-factor rejection remains unchanged.

## Running the source adapters

Use the unmodified original `ore_fx.xml`, `ore_capfloor.xml`, or `ore_fra.xml`:

```python
from ingot.adapters.report_inputs.exposure_linear_lgm_xva import (
    build_original_exposure_linear_lgm_xva,
)
from ingot.adapters.report_inputs.exposure_linear_lgm_reports import (
    render_original_exposure_linear_lgm_reports,
)

run = build_original_exposure_linear_lgm_xva(ore_xml)
reports = render_original_exposure_linear_lgm_reports(run)
```

The model provider uses configured calibration baskets and simulation-market
curves, including all selected index curves. FX forward marks reprice the
actual currency cashflows; FX options and cap/floor optionlets use the source's
unchanged ConstantVariance market vol surfaces, not model-conditional option
formulas. Rate fixings use the native FixingManager convention, where the
first later scenario date backfills required past fixing dates with the
current index forecast. FRA uses advance settlement and named-index fixing;
averaged overnight coupons use QuantExt's Takada log-discount approximation
for the remaining accrual and pseudo daily historical fixings for the elapsed
accrual. The exact original path grid is not augmented by product dates.


The ordinary inactive-CSA FX forward/option XML route also accepts the
reverse physical forward orientation of its selected pair when both
directions share the same Following settlement convention with zero `SpotDays`.
A common positive settlement lag is not supported for the reverse route. Bought and sold
cashflows retain their contractual signs; local NPV is in the sold currency
and the existing market quote is viewed reciprocally where necessary. This
does not add inverse market quote loading, reverse cash-settled forwards or
options, payment overrides, or balances remaining after their value date.

Results expose the typed raw and float32-stored deflated cubes, netting and
trade exposure profiles, CVA/DVA and all six FBA/FCA funding variants, and
source and path identities. Netting is applied before positive/negative exposure.
Inactive CSA uses uncollateralized endpoint valuation. Source-bounded active
bilateral cash CSA supports native Symmetric/Asymmetric MPOR exposure, settled
VM, ExpectedCollateral, COLVA/collateral floor, named own-credit and named
funding calculations, ordinary trade/netting reports and the post-collateral
net cube. Symmetric `Marginal` allocation publishes native signed allocated
trade exposures and XVA. Opening balances, IM, active sensitivities, dynamic
credit and non-BothPay gap-flow modes remain outside this path. The two original FX trades that
mature on the reference date are excluded from the source cube as in ORE.
Native's static credit and funding calculators use the explicit own-default
and funding names even when the corresponding FRA analytic flags are N.
Both the requested and actually computed adjustment sets remain explicit.
Ordinary static XVA selects default curves and recovery quotes from the
configured simulation market, even when the pricing market maps the same
counterparty to a different curve. The classic XVA sensitivity valuation uses
simulation-market credit and pricing-market discounting; relative credit bump
sizes are based on the pricing-market hazard. Ordinary inactive-CSA static XVA
also uses the initial simulation-market discount curve for Basel exposure
report factors when the pricing and simulation base-currency discount
references differ. Ordinary NPV and cashflows continue using the pricing
configuration, and deflation uses the scenario numeraire once. Split
base-currency discount references remain unsupported for active CSA, named
funding and classic `xvaSensitivity`. Nested `cvaSensi` uses the selected
simulation-market discount curve.

Combined and standalone classic `xvaSensitivity` use simulation-market
counterparty credit for XVA valuation and pricing-market hazard to size a
relative credit bump, matching native ORE's separate valuation and shift
contexts. Full classic scenario stacks are currently published only for pure
counterparty-survival shifts; other risk-factor combinations are marked
unsupported. Own-credit shifts are also outside this verified counterparty
scope; a counterparty factor that shares the selected physical default-curve
reference with the configured own obligor is rejected for the same reason.
When classic sensitivity is unsupported in a combined request, INGOT
retains the valid ordinary reports and retires any prior sensitivity stack
outputs. Non-par sensitivity supports distinct pricing and simulation credit
references. Par conversion and Jacobian output still require those references to agree: their helper conversion is rejected for split credit
references until its separate pricing-helper and simulation-valuation roles
are implemented and verified; matching references remain subject to the
configured helper's supported source inputs. Nested `cvaSensi` has different market roles.
It selects the counterparty hazard mapping from the default market
configuration and uses simulation-market recovery and discounting. Each
required mapping must resolve, while the role references may differ. Native
one-factor interventions of default hazard, simulation recovery and
simulation discounting match this selection; ordinary `xva.csv` is unchanged
when nested sensitivity is enabled. Missing role mappings remain unsupported
and are reported explicitly.

For ordinary `Symmetric` XVA on local term swaps and deliverable FX forwards,
with inactive or supported active cash CSA, configured named funding
`YieldCurves` and their OIS benchmark come from the initial **simulation**
market. A missing name falls back to the `YieldCurvesId` selected by the
literal `default` configuration, not to the pricing market or automatically
to the `<YieldCurves id="default">` section. Named funding curves can be
funding-only; neither trade pricing nor model calibration has to use them.
Each configured name must resolve to a supported base-currency ZeroSpread
curve built on the selected base discount curve. Missing or wrong-currency
names block publication of a complete XVA report. On the inactive
`Symmetric` ordinary term-IRS and deliverable-FXF route, either funding name
may be omitted; its internal view uses the base discount curve. When `fva=Y`,
at least one funding name is required. Both names remain required for active
CSA and other routes. Funding through an IBOR or overnight
index's forwarding curve is not supported. ORE tries that interpretation
before named-curve lookup, including for custom indices, so INGOT rejects
names that overlap a selected index forwarding alias or have two or three
hyphen-separated tokens. That is a conservative compatibility boundary,
not an XML validity rule. Use a distinct alias such as `BANK_FUNDING_LEND`
for a genuine `YieldCurves` entry.

Fresh paired native ORE tests moved borrowing and lending quotes separately
on a five-trade, three-netting-set book with 16 paths. All six funding fields
and CVA/DVA matched at reporting precision on every trade and netting row,
with or without the active cash CSA. Pricing-only and decoy-default quotes
had no effect. Funding-only changes left NPV, cashflows, the simulation
cube, scenario data, and the raw and net cubes unchanged within each engine.
CCS and legacy predecessor routes, other products or MPOR modes, and
classic XVA sensitivity still require shared pricing/simulation funding
references; split roles are not established for those routes.

A four-path EUR fixed-receiver term-swap native control (pinned Engine
`bf423b2bfe863914618ff8062a28c58038a0d0ab`) changes only the selected
counterparty mapping from a flat 1% hazard to 2%, holding recovery at 40%.
The shared configuration and pricing-only change both give CVA 19.31,
while a simulation-only change gives CVA 37.97. Across all three cases
ordinary NPV is 1172.337755, cube t0 is 1171.8698, and native and INGOT match
all 325 printed cube rows and both exposure profiles exactly. The opt-in
regression independently stages the same source inputs for each implementation.

A second four-path control holds calibration, projection, portfolio and
simulation-grid inputs constant and changes only the simulation market
configuration. The pricing/simulation role reversal was held out until
the first split case passed.

| Pricing | Simulation | Ordinary NPV | Cube t0 | CVA | Basel EEPE |
|---|---|---:|---:|---:|---:|
| libor | libor | 1172.337755 | 1171.8698 | 19.31 | 1180.97 |
| libor | xois_eur | 1172.337755 | 1182.5642 | 19.53 | 1189.95 |
| xois_eur | xois_eur | 1183.036045 | 1182.5642 | 19.53 | 1189.95 |
| xois_eur | libor | 1183.036045 | 1171.8698 | 19.31 | 1180.97 |

Pinned and INGOT reports agree across all 325 printed cube rows, all 81
serialized sparse float32 cells, both exposure profiles, NPV and XVA in
each case. Fifteen ordinary cashflow rows agree at an absolute tolerance
of `2e-10`. The 324 published future numeraires agree within the existing
`5e-11` absolute bound, with maximum error `3.20e-11`.
This evidence covers the named-role EUR fixed-receiver term swap; split
discount support in other product families retains their existing source
and model controls. Native unrounded raw path marks are not available.

## Fresh independent native comparison (2026-12-08)

Native ORE was run separately from a byte-for-byte copy of the original
Exposure and shared Examples/Input directories. No reference files are used by
the runtime. All runs used 1,000 samples, 81 future dates, seed 42, full
12-coordinate Steps/JoeKuoD7 Brownian bridge and the unchanged raw XML.
The check can be repeated against a separately generated native output folder:

```sh
python scripts/validate_linear_lgm_xva.py /path/to/ore_fx.xml /path/to/native/Output/fx
```

| Source | Native runtime | All native cube rows checked | Maximum absolute cube error (EUR, includes CSV decimal rounding) | CVA/DVA/funding max absolute before cent rounding |
|---|---:|---:|---:|---:|
| FX | 9.35 s | 243,003 | 0.01565 | 0.003529 |
| Cap/floor | 18.36 s | 243,003 | 0.00005 | 0.004201 |
| FRA + averaged OIS | 11.68 s | 324,004 | 0.03130 | 0.005224 |

Every row is inside one native float32 ULP plus CSV rounding. The native
FX USD/EUR scenario values and domestic numeraire across all 81,000
observations agree to maximum absolute errors 5.28e-11 and 2.63e-10.
Netting-set CVAs (EUR): FX CPTY_A 29,383.59; cap/floor CPTY_A 1,258.14,
CPTY_B 643.72; FRA CPTY_A 69,358.25. FRA DVA 167,799.42, FBA 81,687.52,
FCA -11,196.78. Calculated credit/funding rows agree to a cent; a single
FRA trade funding value straddles the cent-rounding boundary. Trade profile
differences are at the whole-unit reporting/FloatNPVCube precision
(max 0.67 EUR); netting profile differences max 0.20 EUR on multimillion
notionals. All reported time axes and time-weighted Basel columns match the
tested comparison. The status is economic agreement for this specific
static-credit exposure scope, not a claim of full side-report or mixed-asset parity.

## Ordinary CLI publication

The unchanged original XMLs now select the common linear LGM route. It
publishes native-shaped ordinary NPV and cashflow files, requested additional
results, compressed sparse simulation cube and aggregation scenario data,
raw and netting cubes, exposure profiles, and native `xva.csv`. Expired FX
trades are excluded from all live ordinary and simulation reports. The
FX NPV and expected-flow metadata follows the source notional/settlement
contract, and averaged overnight cashflows publish the final daily fixing
date in the native projected-interest row.

The three original inactive-CSA raw-only CLI runs still return incomplete status with
`ingot_original_report_manifest.json`: the full requested curves and
today's-market calibration reports remain outstanding. The native side
reports for source-inactive CVA sensitivity and inactive CSA COLVA/floor are
published only after revalidating the raw analytic flags and CSA source hash;
active configurations fail closed rather than using a zero report. The manifest records the retained and full factor
orders, omitted trailing states, excluded expired trades, source digests and
explicit effective adjustment set. Only computed files are published.

Fresh CLI comparison used a second isolated raw-only source copy, with the
native baseline outside that workspace. All 10 original NPV rows are
byte-identical; FX 4 cashflow rows and 69 additional-result rows have exact
keys/types/order and numeric residual below 1e-9. Cap/floor 129 cashflow rows
and 1,624 additional-result rows have exact keys/types/order; max PV residual
below 4e-8, max additional-result numeric residual 5.01e-5. FRA 61 cashflow
rows have exact keys/types/order and max PV residual below 3e-8. All three
raw and net cube report coordinate orders match native; maximum FX net
cube absolute residual 0.125 at float32 rounding scale. All 405,000
aggregation-data rows per case match source coordinate order; maximum FX
spot and numeraire residuals below 6.1e-11 and 2.63e-10. All sparse cube
metadata headers match; nonzero-row omissions/additions differ only for
numerical zero-scale marks (FX <1.6e-10; cap/floor <1.5e-43). The native
local build emitted plain text in `.gz` paths; INGOT intentionally transports
the same native text schema in gzip compression. All printed core XVA
rows match exactly except FRA funding one cent.

All eight fresh native inactive side files were compared byte-for-byte:
four header-only CVA sensitivity files and four COLVA profiles (82 rows
each, including the total summary row). Every file was identical. The
inactive report schema is shared with CCS; active analytics or active CSA
flags explicitly reject this bounded renderer.
