# Original ORE curves-report coverage

> **Checkpoint evidence.** This note preserves the recorded scope, results and limitations of its stated implementation revision; later work may have superseded individual blockers. See [current status](current-status.md) for today’s supported scopes.

The parser reads the active `curves` analytic parameters from the original
`ore.xml`, including configuration, grid, calendar, output filename, and
today's-market calibration options. It follows the pinned ORE `ReportWriter`
column order: selected discount curves, yield curves, index curves, inflation
curves, then default curves; names within each object mapping are ordered by
the source `std::map`. The supported CSV shape is `Tenor,Date,<selected names>`
and curve columns contain source-built discount factors at 15 decimal places.

The grid follows pinned `DateGrid` behavior. A `240,1M` request keeps its
literal month tenors (`1M` through `240M`), advances each from the as-of date
using the selected calendar and Following convention, and drops dates that
adjust onto an already sampled date while retaining the first tenor. A uniform
`1D` grid is counted in working days and reports actual calendar-day offsets;
other explicit day tenors are added to the as-of date and calendar-adjusted.
Unsupported calendars and non-uniform named grids fail closed.

`ingot.adapters.report_inputs.original_curves.inspect_original_curves_report`
examines six unchanged raw inputs from the
pinned ORE Exposure examples, plus the original collateral MPOR `ore.xml` from
the pinned PythonORE examples. It uses the existing verified Exposure market
builders where available, source input hashes, the raw selected market
configuration, and the original analytic grid. It does not run ORE or PythonORE
and does not read their recorded outputs. Per-column coverage contains sampled
values only when a source-built curve matches the selected raw market reference;
unsupported selected columns carry a blocker. The adapter exposes generic
values as `coverage.report_values`; `ingot.reports.curves.render_curves_csv`
refuses the entire file if any selected column is unsupported.

For each original request, the default configuration selects 37 curves and
requests a 240-month TARGET grid. The verified builders currently source these
columns:

| Original request | Source-built curve columns | Selected columns blocked |
| --- | --- | ---: |
| `Exposure/ore_fx.xml` | `EUR`, `USD`, `EUR-EONIA`, `USD-FedFunds` | 33 |
| `Exposure/ore_fra.xml` | `EUR`, `EUR-EONIA`, `EUR-EURIBOR-6M`, `USD-FedFunds` | 33 |
| `Exposure/ore_capfloor.xml` | `USD`, `USD-FedFunds`, `USD-LIBOR-3M` | 34 |
| `Exposure/ore_ccs.xml` | `EUR`, `USD`, `EUR-EONIA`, `EUR-EURIBOR-3M`, `EUR-EURIBOR-6M`, `USD-FedFunds` | 31 |
| `Exposure/ore_swaption.xml` | `EUR`, `EUR-EONIA`, `EUR-EURIBOR-3M` | 34 |
| `ExposureWithCollateral/ore_mpor.xml` | none; no verified market builder is available for that original input | 37 |

All six requests also ask for the separate today's-market calibration report:
four specify `outputTodaysMarketCalibration=Y`; the FRA and MPOR requests use
ORE's default of `Y`. That companion report is not available for these Exposure
markets. The coverage result keeps this blocker separate from the curves CSV
column blockers, so the flag is never silently disabled. None of the six
complete original requests is executable through this bounded report path yet.

The report tests check the exact raw analytic parameters, selected columns,
grid, source-hash ties, per-case supported-column counts, and fail-closed
behavior. They use only raw input XML and market data, not historical reports
or native ORE runs.
