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
`discount_calibration_from_built_market` samples an existing direct-zero
`BuiltMarket` at configured report dates or ORE's 14 default periods. It reads
times, discounts, day counter, and zero rates from the built curve, and binds
the selected quote IDs and values to that curve's `MarketSnapshot` entries.
Caller-supplied quote tuples are not accepted as source evidence. Generic
helper-curve construction still needs a source-bound QuantLib rate-helper
path; it is rejected by this adapter.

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
objects followed by the FX and two IR volatility objects: 176 yield scalar
rows, 18 static volatility rows, and the header. All four source curves are
direct-zero, so `todaysmarketcalibration_cashflows.csv` correctly contains its
native 24-column header and no data rows. The serializer only permits that
empty result when each requested curve has source-bound direct-zero evidence;
helper-bearing curves still require complete typed cash-flow rows. This report
builder returns CSV contents and metadata but is not connected to the CLI or
writing files. Tests build it directly from the original raw inputs. No native
ORE executable or historical report output was used.
