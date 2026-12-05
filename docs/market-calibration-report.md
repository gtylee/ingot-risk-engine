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
`discount_calibration_from_built_market` samples an existing `BuiltMarket` at
ORE's configured report dates, helper pillar dates, or the 14 source default
periods when neither exists. It reads times, discounts, day counter, and zero
rates from the built curve. Direct-zero curves legitimately have no helper
rows; their selected source quote values must still match provenance. Helper
curves require selected quote values and independently repriced implied quotes
whose differences match the supplied calibration errors. The adapter does not
invent calibration errors.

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

`render_calibration_cashflows` covers the pinned 24-column yield-helper
cash-flow schema using already computed typed rows, with native column order,
ten decimal places on most numeric fields, four on notional, and `#N/A` for
explicitly absent optional values. It requires every requested curve to have
supplied rows or explicit source-proven direct-zero status. All four raw
MinimalSetup curves are direct-zero, so their helper cash-flow subreport has
only its header. It does not calculate helper cash flows. The complete original
default report remains gated by complete yield-curve metadata and is not
connected to the CLI. No native ORE executable or historical output was used.
