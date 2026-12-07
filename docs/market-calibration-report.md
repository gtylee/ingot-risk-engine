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

The raw `ore_discountratio_eur.xml` path now snapshots the EUR1D/EUR3M and
USD1D/USD3M live QuantLib helper legs alongside the GBP raw-builder legs. Each
group carries its curve and quote identity, report currency, cashflow dates,
coupon/fixing/accrual fields, and discount factors from the configured role.
Deposit and FRA coupons use their resolved index and projection curve. EUR3M
swaps project on EUR3M and discount on EUR1D; USD3M swaps project on USD3M and
discount on USD1D. The report adapter maps those typed snapshots to
`CalibrationCashflow`; it does not reconstruct the helper schedules.

The completed result has 202 helper ledgers and 10,471 rows: 11 resettable
cross-currency ledgers (2,998 rows) and 191 ordinary ledgers (7,473 rows).
The 191 ordinary ledgers include 175 single-currency ledgers (5,921 rows),
12 GBP/USD basis-swap ledgers (1,544 rows), and four EUR/USD forward ledgers
(eight rows).

A separate post-build comparison against the saved pinned ORE report found
exact row keys, multiplicity, and text fields for all 10,471 computed rows.
Numeric values passed the existing per-field gates without widening them:
amount and present value use `atol=1e-8, rtol=1e-12`; coupon, accrual, fixing
value, and discount factor use `atol=5.1e-11`; notional uses `atol=5.1e-5`;
local-to-base FX conversion is exact. Maximum absolute differences were
`4.26546e-7` for amount, `1.59489e-7` for present value, and `1.64378e-7` for
base present value. Accrual, accrued amount, coupon, fixing value, notional,
discount factor, and local-to-base FX conversion matched exactly at the
rendered precision. The saved report was read only after the independent
raw-input calculation; no reference rows are used by INGOT at runtime. The
compared artifact is
`Examples/CurveBuilding/Output/discountratio/eur_base/todaysmarketcalibration_cashflows.csv`
from pinned ORE source `bf423b2bfe863914618ff8062a28c58038a0d0ab`, SHA-256
`1ac79da1c324a40a88170e792d56a74fa1f74e1c07c130ebae343809a68c86c7`.

The final ledgers follow the pinned ORE report contract. For the GBP/USD basis
helpers, the adapter maps the configured FX source and target to actual helper
legs, applies ORE's receive-source/pay-target signs, adds the market spread to
the configured spread-index coupon, and scales the flat notional by the source
FX spot when the flat leg is domestic. It computes the local-to-base FX factor
from the selected source and target discount curves at the configured FX
settlement date. EUR/USD forward rows use the live `FxSwapRateHelper` implied
points and earliest-date FX conversion, with the configured discount roles.
The immutable typed groups are captured while the QuantLib bootstrap object is
live; the report adapter only maps these values to the 24-column CSV schema.

| Curve object | Helper type | Ledgers | Rows |
| --- | --- | ---: | ---: |
| GBP-IN-USD | XCCY Swap | 12 | 1,544 |
| EUR-IN-USD | FX Forward | 4 | 8 |

All ten selected curve columns, both FX-forward trade reports, existing helper
rows, and helper quote repricing remain unchanged. The exact source report now
has complete computed coverage (`market_calibration_cashflows_report` is
present and the raw request is complete). Quote mutation still stops at the
existing USD/EUR prerequisite source binding (`market differs from pinned
Exposure source`); this work does not change that market builder.
