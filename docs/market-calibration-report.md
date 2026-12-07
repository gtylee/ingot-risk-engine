# Today's-market calibration report contract

The pinned ORE `MarketCalibrationReport` writes
`todaysmarketcalibration.csv` with eight columns:
`MarketObjectType,MarketObjectId,ResultId,ResultKey1,ResultKey2,ResultKey3,ResultType,ResultValue`.
Its default scalar precision is eight decimal places. For a yield curve, it
writes `dayCounter` and `currency`, then `time`, `zeroRate`, and
`discountFactor` at each report pillar. A matched helper adds `mdQuote` and
`calibrationError`; an index curve can add `forwardRate`. Unmatched helpers
appear after the pillar rows.

`ingot.reports.market_calibration.render_yield_calibration_report` implements
this bounded yield-curve row order with complete typed inputs. It requires an
explicit manifest of all requested curve IDs, every pillar vector, and every
computed helper quote and repricing error. Missing or ambiguous fields fail.
`discount_calibration_from_built_market` accepts only the typed raw MinimalSetup
EUR closure. It checks that the built curve provenance carries the closure's
source-file hashes, quote IDs, and selected snapshot values, then independently
reprices the selected direct-zero quote on that curve. A detached
`BuiltMarket`, `MarketSnapshot`, or a coherently altered snapshot is rejected.
The adapter samples configured report dates or ORE's 14 default periods.
Generic helper-curve construction still needs a source-bound QuantLib
rate-helper path; it is rejected by this adapter.

The original MinimalSetup `ore.xml` does not disable today's-market
calibration reporting. Pinned ORE defaults to enabled and includes other
market objects and a separate helper cash-flow report. INGOT's current
`BuiltMarket` does not hold all native helper cash flows, report pillar
configuration, index forwards, or volatility calibration. The raw market
selection resolves to four distinct yield curves (`EUR1D`, `GBP1D`, `EUR6M`,
`GBP6M`), one FX volatility surface (`EURGBP`), and two swaption volatility
surfaces. `MinimalCalibrationManifest.from_raw_todaysmarket` derives those
IDs from the raw XML and `require_complete` rejects absent computed objects.
`build_minimal_setup_volatility_calibration_objects` uses the existing raw FX,
EUR swaption, and GBP swaption source builders to validate selected quote
values and independently reprice configured targets. It emits the static FX
and IR volatility metadata rows that ORE writes for this input. The pinned
curve configuration has no `Report` section, so ORE's volatility report grids
are empty; no expiry or strike rows are invented. The volatility objects keep
source hashes and quote IDs alongside rendered rows.

`build_minimal_setup_default_calibration_reports(engine_input, gbp_input)` now
builds both default calibration report contents from the original raw
MinimalSetup inputs. Its four yield curves are sampled at ORE's 14 default
dates. The selected quote IDs and values are read from the EUR `MarketSnapshot`
and GBP source closure; those closures independently reprice each direct-zero
instrument and carry source-file hashes. Their source-bound objects reject
curve values that do not match the actual source-built QuantLib curves. Native
ORE writes no quote/helper rows for direct-zero yield curves.

The combined `todaysmarketcalibration.csv` result contains the four yield
objects followed by the FX and two IR volatility objects: 204 yield scalar
rows, 18 static volatility rows, and the header. EUR6M includes 14 forwardRate
rows from EUR-EURIBOR-6M; GBP6M includes 14 from GBP-LIBOR-3M, the first
alphabetically selected index alias for its shared curve. Each row adjusts the
unadjusted pillar to the selected index fixing calendar's preceding business
date before calculating the fixing. All four source curves are direct-zero,
so `todaysmarketcalibration_cashflows.csv` correctly contains its native
24-column header and no data rows. The serializer only permits that
empty result when each requested curve has source-bound direct-zero evidence;
helper-bearing curves still require complete typed cash-flow rows. This report
builder returns CSV contents and metadata but is not connected to the CLI or
writing files. Tests build it directly from the original raw inputs. No native
ORE executable or historical report output was used.

## DiscountRatio helper cashflow checkpoint

The raw `ore_discountratio_eur.xml` path now extracts ordinary helper cashflows
while the calibrated QuantLib curve and its helper instruments are still live.
The extract uses each helper's dates, quote, and exposed swap legs; deposit and
FRA coupons use the resolved index and the helper's calibrated projection curve.
The report adapter only maps those typed values to `CalibrationCashflow`.
Together with the existing resettable EUR/USD ledger, the current result has
85 helper ledgers and 6,161 rows: 11 resettable cross-currency ledgers (2,998
rows) and 74 domestic GBP ledgers (3,163 rows).

A separate post-build check against the saved pinned ORE report found exact
row keys, multiplicity, and text fields for all 6,161 computed rows. Numeric
values passed the existing per-field gates without widening them: amount and
present value use `atol=1e-8, rtol=1e-12`; coupon, accrual, fixing value, and
discount factor use `atol=5.1e-11`; notional uses `atol=5.1e-5`; local-to-base
FX conversion is exact. The largest absolute differences were `4.27e-7` for
amount, `1.60e-7` for present value, `1.65e-7` for base present value,
`5.00e-11` for discount factor, `4.99e-11` for coupon and fixing value, and
`4.95e-5` for notional. The saved report was read only after the independent
raw-input calculation; no reference rows are used by INGOT at runtime.
The compared artifact is the saved
`Examples/CurveBuilding/Output/discountratio/eur_base/todaysmarketcalibration_cashflows.csv`
from pinned ORE source `bf423b2bfe863914618ff8062a28c58038a0d0ab`, SHA-256
`1ac79da1c324a40a88170e792d56a74fa1f74e1c07c130ebae343809a68c86c7`.

The full requested cashflow report remains incomplete. The pinned report has
117 remaining helper ledgers and 4,310 rows:

| Helper type | Ledgers | Rows |
| --- | ---: | ---: |
| Deposit | 10 | 30 |
| FRA | 12 | 72 |
| OIS | 50 | 640 |
| Swap | 29 | 2,016 |
| XCCY Swap | 12 | 1,544 |
| FX Forward | 4 | 8 |

The missing rows split across selected curve objects as follows:

| Curve object | Helper type | Ledgers | Rows |
| --- | --- | ---: | ---: |
| GBP-IN-USD | XCCY Swap | 12 | 1,544 |
| EUR3M | Swap | 15 | 1,080 |
| USD3M | Swap | 14 | 936 |
| EUR1D | OIS | 31 | 352 |
| USD1D | OIS | 19 | 288 |
| EUR3M | FRA | 8 | 48 |
| USD3M | FRA | 4 | 24 |
| EUR3M | Deposit | 4 | 12 |
| USD3M | Deposit | 4 | 12 |
| EUR-IN-USD | FX Forward | 4 | 8 |
| EUR1D | Deposit | 1 | 3 |
| USD1D | Deposit | 1 | 3 |

The largest missing class is `Swap`: 29 ledgers and 2,016 rows. It is split
between EUR3M (15 ledgers, 1,080 rows) and USD3M (14 ledgers, 936 rows). The
selected source closures for those curves return frozen curves, helper quote
pillars, and provenance, but discard the live QuantLib helper instruments
before the caller can snapshot their legs. This lane does not own the shared
Exposure curve builders. To emit those rows without reconstructing economics,
their source-bound closure needs to carry typed
`CurveBuildingRawRateHelperCashflowGroup` values captured while each calibrated
helper and curve are live. EUR3M helpers project on EUR3M and discount on
EUR1D; USD3M helpers project on USD3M and discount on USD1D. The groups need the
source quote key and pillar, currency-local coupon and principal flows, fixing
and accrual fields, selected discount factors, and explicit local-to-base FX
roles (1.0 for these single-currency helper reports).

The next largest class is the 12 `GBP-IN-USD` XCCY Swap helpers. The local raw
curve builder currently calibrates those curves with QuantLib's
`ConstNotionalCrossCurrencyBasisSwapRateHelper`; the pinned ORE report path
uses its `CrossCcyBasisSwapHelper` cashflow generator, with the configured
`FX/RATE/GBP/USD` spot role, currency-specific discount handles, spread leg,
and FX-adjusted notional. The raw curve helper's underlying legs alone do not
carry that report contract, so they cannot be serialized as if they were
already equivalent. This class remains unsupported until those source-bound
role and leg economics are available in typed form.

The remaining groups are EUR1D/USD1D OIS and deposit helpers, EUR3M/USD3M
deposits and FRAs, and the four EUR-IN-USD FX-forward helpers. They also require
their actual helper instances or equivalent source-bound cashflow groups from
the selected curve builders. The selected ten curve columns, two FX-forward
trades, and 6,161 existing helper rows remain unchanged. A raw market-quote
mutation still stops at the existing USD/EUR prerequisite source binding
(`market differs from pinned Exposure source`); this checkpoint does not
change that market builder. Accordingly, the case keeps
`market_calibration_cashflows_report=None` and `complete=False` until those
additional source-bound ledgers are available.
