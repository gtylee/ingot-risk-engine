# ORE simulation XML definitions

The ingot.ore_definitions package reads ORE simulation.xml inputs into
immutable, INGOT-owned definitions. It does not build a BuiltMarket, calibrate
a model, generate scenarios, or start an execution run.

    from datetime import date
    from ingot.ore_definitions import parse_simulation_xml

    definitions = parse_simulation_xml(
        "simulation.xml",
        valuation_date=date(2024, 1, 31),
    )

Parsing and execution eligibility are separate. A valid Simulation/Market
section can be parsed on its own for deterministic-risk input. The reader
reports scenario execution blockers in
definitions.execution_capability.reasons; its can_execute_simulation_xml
flag describes this parser-only capability, not the entire engine. Higher-level source adapters assemble executable, validated subsets; see [current status](current-status.md).

## Resolved fields from the synthetic example

The raw example is
[minimal_simulation.xml](../tests/fixtures/ore_definitions/minimal_simulation.xml).
Resolved with valuation date 2024-01-31, it yields:

| Field | Resolved value |
| --- | --- |
| Calendar | TARGET |
| Day counter | Actual/Actual (ISDA) |
| Sequence | MersenneTwister |
| Seed and samples | 17, 128 |
| Discretization | Exact |
| Grid input | explicit 1M,6M,12M |
| Dates | 2024-01-31, 2024-02-29, 2024-07-31, 2025-01-31 |
| Model times | 0, 29/366, 182/366, 336/366 + 30/365 |
| Input-to-grid map | 1, 2, 3 (index 0 is inserted valuation time) |
| EUR LGM | currency-specific, fixed alpha 0.015, fixed reversion 0.02 |
| USD LGM | resolved from default, fixed alpha 0.01, fixed reversion 0.03 |
| Correlation | IR:EUR to IR:USD = 0.25 |
| Market curve defaults | LogLinear interpolation, FlatFwd extrapolation |
| Market index | EUR-EURIBOR-6M |

The model-time fractions come from QuantLib's Actual/Actual ISDA day counter.
The final date is after the TARGET New Year's Day holiday, so it is not assumed
to have a one-year model time.

## Date grids and close-out schedules

Parameters.grid keeps the raw uniform or explicit grid form. When a
valuation date is supplied, Parameters.date_grid adds that date separately
at time zero and resolves all future pillars with the declared calendar and
day counter.

- N,1D advances one working day at a time.
- N,6M creates future six-month multiples from the valuation date.
- Explicit day tenors such as 1D,3D,4D are calendar-day offsets, each
  adjusted Following. Adjusted duplicates are consolidated, and
  source_to_grid_indices maps every source tenor to its resulting point.
- Tenor order must remain non-decreasing after calendar adjustment.

Close-out lag dates live in ResolvedDateGrid.close_out_grid, separate from
the observation dates and the MporMode. A zero-day lag follows ORE's event
pairing: each valuation event closes out at the next grid event. A positive
calendar lag applies the declared period and calendar adjustment. This keeps
calendar dates, event pairing, and ActualDate/StickyDate mode as separate
inputs.

When DayCounter is omitted, the reader uses Actual/Actual ISDA, matching the
native default. The canonical day-counter name is retained in the definitions
and model times are computed with that day counter.

## Model and market definitions

Interest-rate LGM settings retain calibration type, volatility and reversion
types, parameter breakpoints, initial values, parameter transformation, and
calibration instruments, plus the configured float-spread mapping. A
Calibrate=false parameter is marked fixed; a
Calibrate=true parameter is marked calibration_starting_values. The reader
does not claim that a calibration basket has been validated or calibrated.
Currency-specific LGM entries take precedence over the default entry.

Instantaneous correlations retain both factor labels, optional factor indices,
and the configured value. The reader validates duplicate pairs and values
outside [-1, 1].

Market exposes default and curve-specific yield-curve tenors, interpolation
and extrapolation, indices, swap-index discounting mappings, and volatility
expiry/term/tenor coordinates. Market.recorded_data also keeps an immutable
tree of the full source Market subtree, including attributes and raw text.
Market coordinates are configuration fields only; this reader does not define
a separate risk-key scheme.

## Execution capability and limits

The parsed values remain available even when the current scenario engine
cannot execute them. The capability report includes reasons for missing
parameters, model or market sections; unresolved valuation dates; native ORE
sequence types; calibration requests; non-zero ShiftHorizon; Euler
discretization; TimeStepsPerYear; and close-out / MPOR settings.

Native Sobol, SobolBrownianBridge, Burley2020SobolBrownianBridge,
MersenneTwister, and MersenneTwisterAntithetic names are preserved. They are
not silently mapped to NumPy RNGs. Calibration flags and starting values
remain input data, not calibration results. A non-zero LGM ShiftHorizon is
parsed and gated until that transformation is implemented.

This first reader types the IR LGM subset of CrossAssetModel. Other known
model sections and asset coordinates are retained as immutable XML records
and reported as unsupported capability inputs. Calendar and
day-counter parsing covers the calendars and day counters currently used by
the synthetic fixtures and common rates inputs; an unrecognized name fails
closed with a clear parse error.
