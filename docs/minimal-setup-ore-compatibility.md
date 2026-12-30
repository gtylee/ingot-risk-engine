# MinimalSetup source-clock path and recorded EUR cube compatibility

Historical scratch artifact names in this note identify the recorded receipts; they are not distributed files or default runtime paths.

> **Checkpoint evidence.** This note preserves the recorded scope, results and limitations of its stated implementation revision; later work may have superseded individual blockers. See [current status](current-status.md) for today’s supported scopes.

The source-bound MinimalSetup path keeps the process and source-curve clocks
separate. Original ORE `simulation.xml` omits `DayCounter`, so
`ScenarioGeneratorData` uses Actual/Actual ISDA for its 81 process steps. EUR
calibration and source zero curves remain ACT/360; GBP calibration/curves use
ACT/365F. At the first observation, process time is 0.4972677595628415 while
the EUR source curve date time is 0.5055555555555555.

`CrossAssetModelScenarioGenerator` moves the discount curve by process time,
but moves the EURIBOR forwarding curve by observation date. The ordinary CLI
reconstructs both sampled-tenor curves using those separate coordinates. It
fits EUR and GBP swaptions plus six GBPEUR options from the raw source quotes,
then generates the three-factor LGM-measure path with the original
JoeKuoD7/Steps Sobol stream. The EUR factor values `Swap_20y`; the GBP and FX
factors remain in the path result and source manifest. ORE's `NPVCalculator`
writes `NPV * FX / numeraire` into `rawcube.csv`, so the emitted cube values
are explicitly numeraire-deflated EUR marks.

The independent 50-path raw-input run was serialized to
`ingot-ore-compat-50.npz` before comparison with Git object
`bf423b2b:Examples/MinimalSetup/ExpectedOutput`. Sample IDs 1–50 map to
zero-based paths 0–49. No recorded output is read by the runtime adapter.

| Comparison | Result |
| --- | ---: |
| Cube cells compared | 4,050 |
| Mean absolute mark difference | €0.00338612 |
| Largest mark difference | €0.06220991 |
| EPE max absolute difference, 81 observations plus t0 | €0.49134802 |
| ENE max absolute difference | €0.49776133 |
| PFE max absolute difference | €0.52845497 |
| Computed CVA / recorded CVA | €19,538.4287457 / €19,538.43 |
| Computed DVA / recorded DVA | €24,467.7884689 / €24,467.79 |

The mark residual is at recorded CSV rounding/float32-sized precision; this
evidence supports parity for the **bounded 50-path EUR cube and endpoint
exposure/CVA/DVA calculation**, not for all MinimalSetup analytics. The
separate 1,000-path source-count run has no corresponding recorded cube in
this Git object. Both source-count implementations produce CVA €19,958.5839074
and DVA €24,672.5481113; the 1,000-path value is a computed diagnostic, not a
fresh native comparison. The ordinary route now includes the joint GBP/FX
calibration and process states, while the recorded 50-path comparison still
covers only EUR trade marks and endpoint XVA.

The existing `ingot` command exposes the raw 1,000-path source route through
an explicit compatibility option. Set `ORE_SOURCE_ROOT` to an isolated copy of the exact reviewed native source inputs (preserving the Examples layout), `REFERENCE_SOURCE_ROOT` to the reviewed reference checkout, `ORE_EXECUTABLE` to the pinned native binary and `INGOT_ROOT` to this checkout. These earlier commands preserve the historical request; current CLI incomplete status is 255:

```sh
PYTHONPATH=src python -m ingot \
  "$ORE_SOURCE_ROOT/Examples/MinimalSetup/Input/ore.xml" \
  --minimal-setup-compatibility \
  --pinned-input "$REFERENCE_SOURCE_ROOT/Examples/MinimalSetup/Input" \
  --diagnostic-output /tmp/ingot-minimal-setup-cli
```

This explicit option retains the earlier EUR-only compatibility diagnostic.
It validates the unchanged original and companion source inputs before
publishing `npv.csv`, `flows.csv`, `curves.csv`, and separate
`ingot_compatibility_*` cube, exposure, and manifest files. The cube column
states `EUR/numeraire`; the manifest records ACT/ACT-ISDA process time,
ACT/360 source curve time, source/model/stream fingerprints, requested
analytics, and unavailable report details. It does not run the joint
EUR/GBP/GBPEUR calibration.

The ordinary one-argument `ingot Input/ore.xml` route uses the engine
capability dispatcher. It reports each bounded route as `NOT_APPLICABLE`,
`RESOLVED`, or `INVALID_SUPPORTED`; invalid requests that match a supported
capability fail closed instead of falling through to generic parsing. The
joint EUR/GBP profile is identified from the referenced simulation model,
portfolio product shape, active analytics and market-role selectors. Its
selection does not use the as-of date, entrypoint filename, source digest, or a
fixture ID. Across the original 11-entrypoint matrix, only MinimalSetup
resolves to this bounded diagnostic; the legacy Example51 route remains
separate. The dispatcher resolves actual
`Setup` and simulation/XVA file references, the selected pricing engines, base
currencies, active analytics, simulation model and process parameters, and all
four selected market roles. A renamed file reference, relocated input tree,
whitespace-only XML change, or alternate selector spelling is accepted when
the resolved objects and supported terms are unchanged. Market selector
aliases must resolve to the same object mappings used by both staged pricing
views. Input digests are recorded as provenance and bind the files used by
each calculation; the raw entrypoint digest and filenames do not choose this
route. Unsupported engines and path counts other than 1,000 fail before
output is written. If simulation and XVA are both disabled, the route emits
the requested deterministic reports and auxiliary market calibration reports
unless `outputTodaysMarketCalibration` is explicitly disabled on the active
`curves` analytic. This option uses ORE boolean spellings and defaults to true.
The disabled-simulation route emits no simulation artifacts.

For the active simulation/XVA profile, it then runs the source-bound joint
EUR/GBP/GBPEUR path and one-EUR-swap XVA diagnostic. It publishes supported
deterministic reports, source calibration reports, the configured simulation
cube and scenario files, the configured raw/net cube reports,
`exposure_nettingset_CPTY_A.csv`, `exposure_trade_Swap_20y.csv`, `xva.csv`, and
labelled `ingot_compatibility_*` files under the configured `Output` directory.
Run it with:

```sh
PYTHONPATH=src python -m ingot \
  "$ORE_SOURCE_ROOT/Examples/MinimalSetup/Input/ore.xml"
```

When enabled (the pinned ORE default), the command also writes
`todaysmarketcalibration.csv` and `todaysmarketcalibration_cashflows.csv`,
computed from the same raw input files. The latter contains the native header
only because the selected four yield curves are direct-zero curves with no
rate-helper cashflows. The calibration manifest records the four yield
curves, EURGBP FX volatility, both swaption volatility objects, and zero
helper rows. Cube files use ORE's
seven-column `#Id,NettingSet,DateIndex,Date,Sample,Depth,Value` schema with
one t0 row and 81 × 1,000 future rows. The command still exits with status 2:
the full simulation and XVA acceptance gates remain open pending fresh native
comparison. Its manifest sets `ordinary_request_complete` to false and labels
the outputs as diagnostics. No companion checkout or expected output is read
by this route.

The ordinary route uses `run_minimal_setup_joint_xva`, which fits the raw
source EUR/GBP/GBPEUR targets and follows the source `simulation.xml` process:
Actual/Actual ISDA, EUR ACT/360 and GBP ACT/365F calibration clocks, LGM
measure, exact three-factor 81-step Sobol Brownian bridge stream (JoeKuoD7,
Steps ordering, seed 42, 1,000 paths), and ORE sampled-tenor discount and
forward curves. The manifest records EUR, GBP and FX state hashes, source
model/curve fingerprints, joint calibration identity, stream identity, and
numeraire-deflated cube hash. The existing 50-path prefix regression verifies
the EUR first-factor prefix; the new ordinary path computes all three factors.

The earlier €20,627.30 CVA came from the separate
`run_minimal_setup_swap_xva` diagnostic: ACT/365F time, direct conditional
curves, INGOT at-par model calibration, a union event grid, and a PCG64 stream.
That result uses a different model and path sequence from the source-compatible
route, so pathwise comparison across those two engines is not valid. The
ordinary CLI computes its joint-route CVA from the same path marks and
numeraire-deflated cube that it writes. This value has not been freshly
compared to native ORE in this integration run.

The earlier [sampled-tenor diagnosis](minimal-setup-expected-output-diagnosis.md)
measured raw mark values against deflated cube values on an ACT/360 process
grid. Those residuals remain useful as evidence of the coordinate and unit
error; they are superseded for the recorded-cube comparison by this adapter.

## Simulation and XVA report contracts

The raw-only validator declares the seven-column ORE `rawcube.csv` and
`netcube.csv` layouts, the netting-set and trade exposure layouts, and the
22-column `xva.csv` layout. It checks headers, row counts, keys, integer
indices, dates, finite numeric values, and links rounded report values to the
higher-precision path diagnostic. The matrix manifest reports those emitted
artifacts as structurally valid; that is not native numerical acceptance.

The active simulation analytic also requests `cube.csv.gz` and
`scenariodata.csv.gz` as simulation-stage intermediates. The bounded raw-only
route now emits both in the pinned ORE gzip formats from its calibrated source
path run. `cube.csv.gz` contains the same once-numeraire-deflated EUR marks as
`rawcube.csv`, with an as-of value and sparse future date/sample rows. ORE's
valuation calculator divides by the numeraire before storing the mark in its
shared cube; `saveCube` and `ReportWriter::writeCube` then serialize that same
stored value. Future cube cells use float32 storage; t0 is a separate
double-backed field serialized at the stream's nine-significant-digit
precision. The ORE cube also records `storeFlows=false` and
`storeCrSt=0` from the MinimalSetup simulation defaults.
`scenariodata.csv.gz` contains dense values for the EUR-EONIA fixing,
EUR-EURIBOR-6M fixing, and EUR LGM numeraire at 81 future valuation dates and
1,000 samples. EUR is domestic, so ORE omits the EUR FX spot factor. The
validator checks both payload schemas and joins the stored cube values directly
to `rawcube.csv` and `netcube.csv` at their four-decimal report precision. It
does not apply a second numeraire deflation. This is source-format and
internal-consistency validation; these files have not been compared to a fresh
native ORE run.

The full report manifest can therefore report all 12 requested files as
structurally present and valid, while `ordinary_request_complete` remains
false and the ordinary CLI exits 2. A complete report manifest does not mean
the requested analytics or native numerical acceptance passed.

For XVA, the raw XML requests CVA and exposure profiles by netting set and
trade, and disables DVA, FVA, and COLVA. The fixed ORE `xva.csv` schema contains
a DVA column; INGOT writes a computed DVA value there for diagnostic
visibility. The manifest marks that value `DIAGNOSTIC_ONLY`, records that DVA
was not requested, and excludes it from requested-analytic acceptance. The
raw-only validator reports three separate facts: report schemas pass, linked
internal numeric consistency checks pass, and native numerical acceptance is
`NOT_RUN`. The full requested-analytics result remains `NOT_ACHIEVED`.

To reproduce the raw-only 1,000-path CLI run without writing into the Engine
checkout, copy the exact source inputs into a temporary tree and run the ordinary
one-argument CLI. At that historical checkpoint, exit status 2 was expected because the full request remains
incomplete:

```sh
RUNROOT=$(mktemp -d /tmp/minimal-setup-raw.XXXXXX)
mkdir -p "$RUNROOT/Examples/MinimalSetup" "$RUNROOT/Examples/Input"
cp -a "$ORE_SOURCE_ROOT/Examples/MinimalSetup/Input" \
  "$RUNROOT/Examples/MinimalSetup/"
cp "$ORE_SOURCE_ROOT/Examples/Input/pricingengine.xml" \
  "$RUNROOT/Examples/Input/"
(cd "$RUNROOT/Examples/MinimalSetup" &&
  PYTHONPATH="$INGOT_ROOT/src" python -m ingot Input/ore.xml)
```

The selected 11-case original-input matrix (one complete Example51 report
contract, one MinimalSetup route with structurally validated reports but
native acceptance pending, and nine first-blocker classifications) can be
rerun with its preserved or regenerated pinned-source inventory. The historical matrix runner also assumes configured legacy reference lanes when selected; see [current test setup](parallel-unit-tests.md) for a portable gate:

```sh
env -u INGOT_NATIVE_ORACLE -u PYTHONPATH \
  python -B scripts/run_ore_examples_fast.py --ore-root "$ORE_SOURCE_ROOT" --python "$(command -v python)" \
  --inventory /tmp/ore-examples-inventory-final.json \
  --timeout 90 \
  --output /tmp/ore-examples-minimalsetup-report-contract-2026-12-05.json
```

The matrix result's top-level `PASS` means the cases were classified and the
report contracts were checked; it does not mean the nine unsupported cases or
the incomplete MinimalSetup request passed native pricing/XVA acceptance.

## Fresh native run needed for acceptance

No native executable was run for this integration. The Engine source checkout
is pinned at `bf423b2bfe863914618ff8062a28c58038a0d0ab`; an acceptance run must
verify the executable's embedded revision with `ORE --hash`, or rebuild it
from that exact source revision if it cannot prove the match. Run in a fresh
temporary tree so original inputs and existing Engine output remain
untouched. Preserve the relative `Examples` layout because simulation
references the shared `Examples/Input/pricingengine.xml` file. For example:

```sh
RUNROOT=$(mktemp -d /tmp/minimal-setup-native.XXXXXX)
mkdir -p "$RUNROOT/Examples/MinimalSetup" "$RUNROOT/Examples/Input"
cp -a "$ORE_SOURCE_ROOT/Examples/MinimalSetup/Input" \
  "$RUNROOT/Examples/MinimalSetup/"
cp "$ORE_SOURCE_ROOT/Examples/Input/pricingengine.xml" \
  "$RUNROOT/Examples/Input/"
cd "$RUNROOT/Examples/MinimalSetup"
"$ORE_EXECUTABLE" \
  Input/ore.xml
```

Record the source revision, binary hash/version, exact raw input hashes, and
fresh output hashes. Compare the 81,001 keyed rows of both raw/net cubes, all
82 netting-set and trade exposure rows, and the two-row XVA report using the
declared ORE serialization precision. Confirm native ORE emitted the two
simulation-stage intermediates. Compare CVA as requested; record DVA separately
as an unrequested diagnostic and do not use it to claim acceptance. Any path,
key, or numeric residual outside the declared report-precision bounds keeps
acceptance closed. The retained 50-path expected cube is not a substitute for
this fresh 1,000-path run.
