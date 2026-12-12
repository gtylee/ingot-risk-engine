# ORE market-loader snapshots

For the supported original-XML linear Exposure route, INGOT can write three
native-format snapshots alongside the priced reports. These are a record of
what the source loader supplies, not a list of what the portfolio actually used.
They are reconstructed from the original XML and raw source files; native ORE's
reports are comparison evidence only.

| File | Selection and ordering |
| --- | --- |
| `marketdata.csv` | As-of quotes selected by the union of configured Today's Market mappings, including mappings that no open trade uses. Sorted by datum ID. |
| `fixings.csv` | All date-eligible raw fixings in the standalone CSV loader, including names not used by the portfolio. Sorted by fixing ID, then date. |
| `dividends.csv` | Raw cash dividends for equities in the mapped default market. Sorted by equity ID, then ex-date. Header-only after the selected set is proved empty. |

Files use native headers, ISO dates and ten digits after the decimal point.
Within ordered raw file lists, the first eligible record for the same identity
wins. FX spot is the exception: if both orientations were loaded, the native
dominance convention chooses which raw orientation remains; a lone inverse
quote is not inverted for presentation. Old CDS base-correlation IDs take their
native canonical names before duplicate handling.

Historical fixings include same-day entries unless the source sets
`implyTodaysFixings`. The explicitly configured CSV `fixingCutoff` can admit
entries through that date even in the imply-today mode; it is separate from the
runtime `fixingCutOffDate`. A nonempty runtime setting must still be a valid
ISO or compact calendar date in this scope, but does not affect which CSV
fixings appear. The native false settings for `eomInflationFixings` and
`useMarketDataFixings` retain the supported default policies; invalid flag
spellings do not initialize the loader. Dividend snapshots are not as-of forecasts: both
historical and future raw events can be present. An omitted payment date uses the
ex-date.

The manifest reports each inventory independently under `market_loader`, with
row counts and source hashes. An unrepresented input does not generate a
shortened file or a pretend empty header. The supported market quote grammars
include the explicit curve quotes and the bounded configured option-quote
selectors verified against public ORE inputs; a selected, unrepresented
recipe such as an FX-volatility smile leaves `marketdata.csv` unavailable.
Binary loaders, non-default fixing-loader policies and distinct analytic loader
source files are not covered. A configured reference-data file is bound and
must be well-formed empty `<ReferenceData/>`. A nonempty reference inventory
is outside the common loader scope; in particular it may rename dividend
sources. It is not treated as a missing or malformed file. The snapshots
do not broaden support for any pricing, calendar, currency, valuation or
calibration input.

All three snapshots depend on successful common loader initialization. Missing
or malformed market or curve configuration, a configured but unreadable
source file, or a structurally invalid raw CSV record can abort the loader
before it emits any snapshot. This includes invalid numeric fields or dividend
dates on records that would not otherwise be selected. An omitted market,
fixing or dividend filename instead means an empty source list. Once the
shared source is valid, an unrepresented quote recipe need not prevent the
two independent fixing and dividend inventories.

A successfully exported loader file does not complete a financial calculation.
Conversely, an unavailable implicit native snapshot can keep the overall
request incomplete even when the core analytics and prior artifacts are
complete. Valid inventories can still be reported when a separate valuation
or calibration input is unsupported.
