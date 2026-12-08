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
| Raw boundary | `src/ingot/adapters/ore_input.py`, `domain.py` | Parse the supported pricing XML subset into frozen typed values. |
| ORE simulation definitions | `src/ingot/ore_definitions/` | Preserve supported simulation/model/market XML fields as immutable definitions and report execution blockers; no XML-to-scenario runner exists. |
| Market | `market_types.py`, `market.py` | Select raw quotes, construct configured curves and FX/fixing state, and compile contractual schedules. QuantLib is confined to this layer. |
| Deterministic pricing | `pricing.py`, `capfloor/` | Price evaluated signed cashflows, FX forwards, and normal-vol cap/floors without reopening files. |
| Report schemas and analytics | `reports/` | Keep reusable CSV schemas, typed additional-result values and serializers, plus generic report analytics. Do not parse fixture-specific ORE XML here. |
| Source report adapters | `adapters/report_inputs/` | Bind selected raw ORE entrypoints and portfolios to typed report inputs; keep source hashes, supported selectors and rejection rules at this boundary. |
| Command | `engine.py`, `cli.py` | Orchestrate one request and return a nonzero command status on errors. |
| Curves and paths | `curve_views.py`, `scenario_identity.py`, `simulation/` | Expose continuous discount curves and explicitly labelled LGM/limited FX factor paths. |
| Path valuation | `scenario_pricing/` | Value the supported single-currency EUR swap from explicit path states and curve views. |
| Exposure kernels | `exposure/kernels.py` | Deflate marks, net by set, calculate EPE/ENE/PFE, and integrate simple CVA/DVA profiles. This is a kernel boundary, not full production XVA. |
| Closeout exposure | `exposure/closeout.py` | Deflate raw closeout values once at exact `tau` numeraire dates while retaining default-probability increments at `t`; no CVA/DVA integration. |
| Collateral | `collateral/` | Run discrete same-currency cash VM, accumulate explicitly factored MPOR gap flows, and calculate raw frozen-collateral closeout on exact grids. |
| Validation | `scripts/compare_native.py`, `scripts/compare_pythonore.py`, `validation/fast/`, `tests/` | Keep native and PythonORE runs external to pricing, with raw-only process inputs and explicit schemas/provenance. |

The report-layer move is in progress. The source-bound modules moved in this
pass, the remaining pinned-input report modules, and the untouched
CurveBuilding ownership boundary are listed in
[`reports-layer-inventory.md`](reports-layer-inventory.md).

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
values or synthetic inputs. `collateral/` adds discrete cash variation margin,
explicit MPOR gap accumulation and frozen-collateral closeout from raw
same-currency marks. `exposure.closeout.deflate_closeout_paths` divides those
raw closeout values once by `N(tau)` on exact closeout dates, retaining default
probability increments at the default dates `t`. The typed result is distinct
from `DeflatedExposureProfiles`; no collateralized closeout CVA/DVA integration,
credit-curve construction, wrong-way risk, or production XVA parity is claimed.
The scenario design note records the larger proposed market interface.

An additional, deliberately narrow source adapter now reuses the ORE
`calculationType=Symmetric` default-cube ledger for one mixed CCS/IRS netting
set with an active same-currency cash CSA, directional thresholds/MTAs, and
positive MPOR. It binds the CSA, index fixings and credit curves from the
selected raw source entrypoint, then produces net exposure and CVA/DVA reports.
Its scoped 32-trade native comparison and limits are recorded in
[`active-csa-mixed-swap-validation.md`](active-csa-mixed-swap-validation.md).
This does not widen the generic raw-mark closeout kernel or claim trade-level
marginal allocation, multi-netting or full XVA parity.

The collateral value objects are `CsaTerms`, `MarginEventSchedule`,
`CollateralStatePaths`, `CloseoutSchedule`, `PaidCashflowLedger`,
`GapCashflowAccumulationFactors`, `GapCashflowPaths`, and
`CollateralizedCloseoutPaths`. `CsaTerms` defaults thresholds, MTA, settlement
lag and remuneration to zero, but callers must provide a currency. This models
terms for an already-selected active CSA; there is no active/inactive flag.
`GapCashflowAccumulationFactors` require an explicit policy ID and factors in
`[default,payment,path]`; `collateral.gap.accumulate_gap_cashflows` applies them
only to paid amounts in `(default, closeout]`. `GapCashflowPaths` carries raw,
already accumulated sums under the `accumulated_to_closeout` convention. Each
default date is a separate scenario:
due transfers settle before that date's call, that day's new call is suppressed, pending
transfers are cancelled, and the settled amount is frozen and remunerated to
the exact closeout date. The returned exposure is raw currency amount.

`ore_definitions.parse_simulation_xml` parses ORE simulation/model/market
settings into immutable `SimulationXmlDefinitions`. It keeps the original XML
records and reports capability blockers separately; parsing does not mean the
scenario engine can execute that request. See [`simulation-xml.md`](simulation-xml.md).

`validation/fast/` holds external PythonORE report contracts and analytic
checks. `scripts/compare_pythonore.py` runs one pinned lane in separate
processes; `scripts/benchmark_pythonore.py` measures matched, checked kernels.
Neither is imported by valuation. See [`fast-validation.md`](fast-validation.md).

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
