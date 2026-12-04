# INGOT architecture and supported boundaries

INGOT is an independent Python valuation engine with an ORE-compatible raw
input boundary. The runtime does not import ORE or PythonORE and never reads
reference reports. Native ORE and PythonORE are separate validation tools;
their dated results are evidence about specific fixtures and builds, not
runtime dependencies or a general parity claim.

## Runtime flow

```text
ORE XML / raw Input files
          |
          v
adapters.ore_input -> RunRequest -> market snapshot -> BuiltMarket
                                          |                 |
                                          +-> schedules -----+
                                                            v
                                      cashflow evaluation / cap-floor strip
                                                            |
                                                            v
                                              pure price -> typed result
                                                            |
                                                            v
                                                   ORE CSV reports
```

The CLI calls `engine.run`. Parsing, market construction, schedule compilation,
instrument evaluation, and pricing finish before `reports.ore_csv` publishes
any requested file. Unsupported active inputs fail closed. Reports are
rendered in memory and staged before atomic replacement, so a failed request
does not publish a partial valuation.

| Area | Main files | Responsibility |
| --- | --- | --- |
| Raw boundary | `src/ingot/adapters/ore_input.py`, `domain.py` | Parse the supported XML subset into frozen typed values. |
| Market | `market_types.py`, `market.py` | Select raw quotes, construct configured curves and FX/fixing state, and compile contractual schedules. QuantLib is confined to this layer. |
| Deterministic pricing | `pricing.py`, `capfloor.py` | Price evaluated signed cashflows, FX forwards, and normal-vol cap/floors without reopening files. |
| Reports and command | `reports/ore_csv.py`, `engine.py`, `cli.py` | Orchestrate one request, create the supported CSV schema, and return a nonzero command status on errors. |
| Curves and paths | `curve_views.py`, `scenario_identity.py`, `simulation/` | Expose continuous discount curves and explicitly labelled LGM/limited FX factor paths. |
| Path valuation | `scenario_pricing/` | Value the supported single-currency EUR swap from explicit path states and curve views. |
| Exposure kernels | `exposure/kernels.py` | Deflate marks, net by set, calculate EPE/ENE/PFE, and integrate simple CVA/DVA profiles. This is a kernel boundary, not full production XVA. |
| Collateral | `collateral/` | Run discrete same-currency cash VM and frozen-collateral closeout on exact raw mark grids; output is not bridged into CVA/DVA. |
| Validation | `scripts/compare_native.py`, `tests/`, `tests/oracle_records/` | Run external engines on independent raw-only copies and compare generated outputs. Never imported by valuation code. |

## Dependency and state rules

- The adapter owns file paths, XML shape, and supported-input rejection. Domain
  objects contain values and validation, not XML nodes or QuantLib handles.
- Market compilation receives typed requests and owns QuantLib calendars,
  schedules, helper curves, and its process-global evaluation-date changes.
  Global dates are restored with `finally` blocks.
- Contractual schedules are distinct from market-evaluated cashflows. This
  allows a schedule to be reused with a different explicit curve state.
- Pure pricing consumes evaluated values. It does not read files or call the
  external validation harness.
- Scenario values carry `ScenarioIdentity`: run ID, base and measure
  currencies, measure, reference date, clock and ordered path IDs. Compatible
  shape alone is not enough to combine arrays.
- Raw marks and numeraire-deflated marks have distinct types. Deflation occurs
  once, and the CVA/DVA kernel accepts only the deflated profile type.
- Unsupported conventions, missing historical fixings, missing FX orientation,
  out-of-horizon curve requests and identity mismatches raise errors rather
  than silently selecting a proxy.

## Current implementation scope

Deterministic valuation covers the explicitly parsed swap, deliverable FX
forward, and vanilla single-strike cap/floor inputs. Supported curve recipes
are configured direct zero rates and the configured overnight deposit/OIS
helper family. The market compiler stores explicit provenance for selected
quotes, curve/convention inputs, FX orientation and any explicitly implied
as-of fixing. Cap/floor term normal vols are stripped to a normal optionlet
surface and queried without surface extrapolation.

Scenario support is narrower than a general scenario market. `simulation/`
implements one-factor LGM paths and a limited quote-measure FX path with
deterministic rate curves. It does not calibrate an LGM model or turn factors
into scenario discount/forward curves. `scenario_pricing/` values one supported
EUR fixed/6M-floating trade only when its curve/model fingerprints match the
simulated run. The raw-input orchestration accepts one trade whose configured
EUR discount and EURIBOR-6M projection mappings both select the same source
curve. It builds a pure continuous view from that curve's original interpolation
knots; observation and contractual event dates do not refit the curve. Floating
projection must declare the contractual-accrual-period convention, and output
retains any mismatch between contractual end and standard index maturity.
Active future accrual, fixing and payment dates must be on-grid; already-started
unpaid coupons require raw observed historical fixings. Delayed payments and
index/payment accrual mismatch are rejected.
`exposure/` supplies pure array kernels that can consume adapted scenario
values or synthetic inputs. `collateral/` adds discrete cash variation margin
and frozen-collateral closeout from raw same-currency marks. It does not provide
a bridge from closeout results into the separate numeraire-deflated CVA/DVA
integration, credit-curve construction, wrong-way risk, or production XVA
parity. The scenario design note records the larger proposed market interface.

The collateral value objects are `CsaTerms`, `MarginEventSchedule`,
`CollateralStatePaths`, `CloseoutSchedule`, `GapCashflowPaths`, and
`CollateralizedCloseoutPaths`. `CsaTerms` defaults thresholds, MTA, settlement
lag and remuneration to zero, but callers must provide a currency. This models
terms for an already-selected active CSA; there is no active/inactive flag.
`GapCashflowPaths` must carry raw amounts under the
`accumulated_to_closeout` convention. Each default date is a separate scenario:
due transfers settle before that date's call, that day's new call is suppressed, pending
transfers are cancelled, and the settled amount is frozen and remunerated to
the exact closeout date. The returned exposure is raw currency amount.

## Validation evidence and its limits

`docs/acceptance.md` records fixture-specific native ORE evidence for the
deterministic pricing slices. `docs/validation-infrastructure.md` records the
historical ten-fixture native/INGOT matrix and separate PythonORE outcomes.
Those records identify inputs, versions, tolerances and observed residuals;
they are not a claim that every supported-looking market configuration has
been validated. In particular, cap/floor flow PV uses a fixture-specific
absolute tolerance of `2e-7` and NPV `5e-7`, with the observed residual and
QuantLib versions documented there.

Simulation, pathwise valuation, exposure and collateral tests are local
implementation evidence. Some exposure and collateral tests deliberately use
synthetic cubes; such results must be described as synthetic kernel checks, not
native ORE scenario parity.
No fresh native scenario comparison is implied by deterministic acceptance
records. Run the regular suite with:

```sh
python -m pytest -q
```

External native comparisons are opt-in and require a separate installed ORE
executable. See [validation infrastructure](validation-infrastructure.md) for
the raw-only process contract and [developer walkthrough](developer-walkthrough.md)
for formulas, units, shapes and extension guidance.
