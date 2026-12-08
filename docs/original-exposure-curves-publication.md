# Original Exposure report-market curves

## Raw source coverage and publication

The selected curves analytic is a different concern from the trade-pricing
market. A given portfolio may use only a handful of references while the
configured curves report requests the entire default market. The report
adapter now follows that explicit selector, reuses the source-built objects
already present in the market assembly, builds the remaining selected
discount/projection curves with the raw helper closure, and adds direct-zero,
zero-spread and default curves using the existing generic raw recipes.

For the original FX, FRA, cap/floor and CCS entrypoints, this produces **31 of
37 selected columns**, namely all 26 rates/FX discount, yield and index
columns and all five selected credit columns. Six inflation index projection
columns are intentionally outside the current scope.

- `curves_supported.csv` contains the 31 computed columns in the same order
  and on the same 240 monthly report rows as ORE. The generic period label
  formatter uses native spelling (for example, 1Y1M rather than 13M).
- `curves_coverage.csv` lists every selected column, raw object reference,
  computed/unsupported status, source SHA-256 hashes or a concrete blocker.
- The original `curves.csv` is **not** falsely marked complete or emitted as
  a truncated file. The overall CLI retains its explicit nonzero incomplete
  status.

For the FRA input, outputTodaysMarketCalibration is omitted; ORE's default
is enabled. The manifest now reports the actual outstanding request rather
than treating the companion as inactive.

## Independent numerical comparison

With source-only staged inputs and no native Output directory, compare the
computed subset to independently saved native ORE reports after calculation.

| Raw entrypoint | Scoped columns | Dates | Values compared | Max absolute difference |
|---|---:|---:|---:|---:|
| Exposure FX | 31 | 240 | 7,440 | 4.37e-13 |
| Exposure FRA | 31 | 240 | 7,440 | 4.37e-13 |
| Exposure cap/floor | 31 | 240 | 7,440 | 4.37e-13 |
| Exposure CCS | 31 | 240 | 7,440 | 4.37e-13 |

Every selected column name, tenor, date and column order matches the saved
native result. Largest differences by column are BANK survival 4.37e-13,
USD-LIBOR-6M 2.10e-13, EUR-EURIBOR-12M 1.96e-13 and CHF discount 7.11e-14.
No native run or reference output is used by INGOT.

## Calibration report boundary

The original full today's-market calibration companion is still incomplete.
For the independently saved CCS source, the native calibration file contains
2,694 yield-curve rows for 24 objects, 392 inflation rows, 16 IR-volatility
rows and 10 FX-volatility rows. Its calibration cashflows contain 19,027
yield-helper cashflow rows and 184 inflation-helper rows. The validated
discount/survival curves are not a substitute for those source-configured
helper instrument ledgers and calibration-result keys. Consequently the
original two calibration files remain explicitly unsupported in these
report manifests; no zero or guessed instrument-level data is emitted.
