# Scoped CurveBuilding reports

`ingot.adapters.report_inputs.curvebuilding_reports.build_curvebuilding_scoped_reports`
combines two independently source-bound inputs: deterministic portfolio values
from `price_curvebuilding_portfolio` and sampled curves from
`inspect_curvebuilding_curves_report`. It returns in-memory CSV text and a
manifest; it does not write files or read native output at runtime.

For the pinned `ore_consistency_ois.xml` input, the scoped bundle contains:

- `npv.csv` for 278 priced trade IDs (251 swaps and 27 FRAs). All 278 rows match
  the saved `ExpectedOutput/consistency/ois/npv.csv` exactly.
- `flows.csv` from the computed swap coupon, simple notional exchange, and FRA
  settlement values, serialized through the shared ORE cashflow schema. The
  report adapter follows the pinned leg ordering: coupon legs first, followed
  by any separate notional legs. The saved OIS output contains no `flows.csv`,
  so this report has schema and computed-value checks, but no native row-by-row
  numeric parity claim.
- `curves.csv` with the 31 source-built columns, in their original relative
  order, sampled on the requested 240-date grid. The six selected inflation
  columns remain omitted and are listed as blockers; no values or placeholder
  columns are supplied. An independent pinned native run has the original
  `curves.csv`: dates and all 31 in-scope column names match; 30 columns match
  within `1e-12`, while the known BANK survival curve gap remains
  `9.1583136853e-5` at 11M. This comparison does not make the report complete.

The result records 25 deferred unique swap IDs and 11 duplicate-ID input rows.
The raw market selection has no usable SEK-to-EUR spot path; the RUB-MOSPRIME
rows have a CHF leg currency and no selected RUB forwarding curve. Both groups
remain absent from the scoped NPV and cashflow rows.

The raw request enables today's-market calibration reporting. The scalar and
helper-cashflow files, `todaysmarketcalibration.csv` and
`todaysmarketcalibration_cashflows.csv`, remain unavailable: current coverage
keeps sampled curve values and selected helper residual summaries, not the
complete selected ORE calibration metadata and helper cashflow ledger. The
saved OIS `ExpectedOutput` has no calibration files, but a separate source-
identical ORE run does provide them for offline comparison. A temporary
diagnostic capture of helper rows for the eight raw CHF, GBP, and JPY curves
produced 5,929 candidate rows. The native file has 5,617 rows for those same
curves; only 3,008 rows matched exactly after serialization, 2,609 common rows
differed, and 312 candidate rows had no native identity. That capture was not
integrated, and it is not suitable for report output. The other selected yield
curves also lack a complete source helper ledger. Both files remain listed in
`unavailable_reports`; the bundle reports `complete_for_raw_request == False`.

The native run has no trade-level `flows.csv`, so the computed trade cashflows
have no independent row-by-row numeric comparison. The calibration cashflow
file is comparison evidence only and is never read by report generation.

The saved OIS expected-output directory contains only `npv.csv`. Historical
rows are used by the focused NPV test as an after-computation comparison and
never feed report generation. The independent native run is used only for
after-computation comparison, never as a runtime input.
