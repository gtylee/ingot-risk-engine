# Original Exposure report-market curves

## What the curves report shows

The report follows the curves analytic's configuration, not the smaller set
of curves needed to price the portfolio. It samples the configured discount
and forwarding discount factors, zero-inflation index levels (CPI, not
inflation rates), and credit survival probabilities. The CPI levels use the
configured nominal curve, historical monthly fixings and, where configured,
seasonality. The report does not need an inflation trade in the portfolio.

- The default configuration on the tested mixed rates/FX and FRA books
  publishes all **37 requested columns** in `curves.csv`: 26 rates/FX
  columns, six CPI indexes and five credit columns.
- A nondefault configuration publishes only the objects it selects. The
  tested alternative uses local discount curves and two CPI indexes, UKRPI
  and USCPI, across 36 monthly dates.
- If a requested object cannot be built, INGOT does not publish a truncated
  file under the configured report name. It emits the supported subset and
  a coverage CSV when available. In the missing-base-fixing test, USCPI is
  the only blocked column and the manifest marks the curves report partial.

## Independent comparison

INGOT and pinned native ORE ran separately from the same raw inputs, with
no native outputs supplied to INGOT. The comparison checks ordered columns,
tenor and date keys, 15 displayed decimal places, and numeric values to the
existing absolute tolerance of `5e-12`.

| Case | Compared columns | Dates | Maximum absolute difference |
|---|---:|---:|---:|
| Mixed rates/FX, default | 37 | 240 | 4.37e-13 |
| Public FRA, default | 37 | 240 | 4.37e-13 |
| Mixed rates/FX, alternative configuration | 28 | 36 | 4.51e-14 |
| Mixed rates/FX, missing USCPI base fixing (diagnostic subset) | 36 | 240 | 4.37e-13 |

On the default mixed book, the six CPI columns matched within `5.69e-14`,
and the 7,440 previously supported cells and unrelated report files were
unchanged from the prior INGOT run.

## Separate calibration reports

A complete curves report does not make the today's-market calibration
companion complete. The companion has separate market-object metadata and
instrument cashflow ledgers. The existing rates-scoped reports remain
partial rather than publishing either native companion filename with
missing rows. Calibration is enabled by default when the parameter is
omitted, as it is on the public FRA input. The CLI may return success for
its requested core analytics while the manifest still reports
`complete: false` for the overall request.
