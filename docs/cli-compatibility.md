# Command-line compatibility

## Try the included EUR swap

From the repository root, with the [checkout environment active](../README.md#get-started),
copy the raw input to a temporary case directory so its relative paths resolve:

```sh
CASE=$(mktemp -d)
cp -R tests/fixtures/minimal_eur_swap/Input "$CASE/"
(cd "$CASE" && ingot Input/ore.xml)
head -n 2 "$CASE/Output/npv.csv" "$CASE/Output/flows.csv"
```

For this input, the first report shows an NPV of EUR 1,335.21 for
`Swap_20y`. The second lists signed cashflows and their present values. The [fixture](third-party/README.md) is adapted from
ORE MinimalSetup and requests only these analytics. To run your own supported
case, keep its configured input layout and call `ingot Input/ore.xml` from
the case directory. The Python equivalent is `python -m ingot Input/ore.xml`.

Like ORE, the process CLI binds relative `Setup/inputPath` and
`Setup/outputPath` to the **launch directory**, even when the entrypoint
is an absolute path to another directory. No source lookup falls back to
a conflicting file beside that XML. Split layouts are verified for
generic ordinary pricing and for the ordinary CCS and saved CCS routes;
specialty routes that still require a source case layout reject split
relative paths explicitly. Relative publication must stay under the
launch directory, separate from input data. Python path-only adapters
(and an explicit `ingot.cli.main([...])` call) still default to the
source case directory.

CSA files in scoped XVA calculations, exercise, CVA sensitivity and companion
reports bind the configured local filename under the same resolved Input
directory. The selected regular file's exact bytes and digest are retained;
a missing or symlinked CSA is not a reason to inspect sibling XML-directory
decoys or replace a previously published generation. The legacy Symmetric MPOR
predecessor/consumer transport requires both entrypoints to be siblings in the
same configured case Input; alternate layouts are refused before selecting a
producer or a consumer CSA. The original source-case API remains independent
of the process working directory.

## Native command behavior

The pinned ORE executable was built from `bf423b2bfe863914618ff8062a28c58038a0d0ab`
and reported version `1.8.15.0`. Its entrypoint in `App/ore.cpp` accepts exactly
one positional XML argument. `--version` and `-v` print the ORE version;
`--hash` and `-h` exit successfully (this build prints no hash because it has no
embedded `GIT_HASH`). It has no help option: `ore --help` tries to open a file
named `--help`.

The pinned process sends usage and errors to stdout, leaves stderr empty, and
returns 255 for a missing argument, an invalid argument count, or a failed
request. A fresh invalid-file probe produced:

```text
$ ore missing.xml

an error occurred: Failed to open file missing.xml
```

INGOT uses the same channel and exit status. Its `--version` switch prints
the installed INGOT distribution version. It treats `--help` as an input path. For `--hash`, this Python build says that no source hash is embedded;
it does not print an ORE version or claim an unavailable revision.

## Interpreting completion

The original-report dispatcher publishes
`ingot_original_report_manifest.json`. It records overall `complete`,
`core_analytics_complete`, and individual artifact status and blocker details.
For the core predicate, the requested analytics among NPV, cashflow,
simulation and XVA each need a requested main artifact marked `COMPLETE`;
additional results and market calibration are supplemental. A return code of
0 can therefore accompany `complete: false` when
`core_analytics_complete: true`. The CLI prints that supplemental reports
remain incomplete. Use the overall flag and the artifact inventory if your
workflow needs every requested file; do not treat exit 0 or an existing CSV
as proof of complete ORE report coverage. Other routes keep their own
completion contract and may return 255 with partial reports.

See the [shared dispatch contract](architecture/ore-report-dispatch-contract.md)
and [current evidence](current-status.md).

## Lean CCS-containing swap reports

The default source behavior remains unchanged, including full configured
publication. For the supported CCS-containing swap exposure route, use
ordinary native ORE XML controls to request fewer output files without
changing the calculation:

| Analytic | Parameters |
| --- | --- |
| NPV | Keep `active=Y`; set `additionalResults=N` if individual pricing details are unnecessary. |
| Cashflow | Set `active=N` if no cashflow file is required. |
| Simulation | Keep `active=Y`; set `cubeFile` and `aggregationScenarioDataFileName` empty to omit saved cube/scenario files. |
| XVA | Keep `active=Y`, CVA and requested exposure profiles enabled; set `cubeFile`, `scenarioFile`, `rawCubeOutputFile`, `netCubeOutputFile` empty. |

In the native convention, the nonempty simulation `cubeFile` controls both
persisted simulation cube and aggregation scenario publication. With a cube
requested, a missing aggregation filename defaults to `scenariodata.csv.gz`.
Raw/net CSV publication is independently controlled. When supplied, XVA
cube/scenario references must match the selected simulation outputs in this
bounded route. This is not an XVA-only loader for arbitrary external cubes. A separate
[scoped saved CCS replay route](ccs-paired-nolag-saved.md) accepts matching
source-selected transports and reports incomplete supplemental re-export.

The calibrated simulation, native mark storage, complete legal-net exposure
and XVA still execute. The manifest records in-memory scenario completion
and marks omitted outputs `NOT_REQUESTED`; it does not make missing analytics
look successful. The 84-swap benchmark retained NPV/XVA, all 89 requested
exposure profiles, and configured small side reports in 103 files (1.69MB).
See [the measured lean vs full-publication results](performance.md#same-calculation-lean-output-configuration).
Other source routes retain their own explicit output contracts.

The optional `ingot ore.xml --scenario-backend torch-cpu` switch selects
float64 CPU Torch forward pricing for eligible source CCS-containing swaps
with inactive CSA. Install `.[aad]` first. The default is NumPy; the switch
does not provide XML AAD Greeks or enable unsupported products/CSA modes.

## Fresh Example 51 run

The comparison copied only `Examples/Legacy/Example_51/Input` and the shared
`Examples/Input` source files to separate temporary roots. No `ExpectedOutput`
files were staged or read. Both commands ran from the copied case directory:

```text
$ ore Input/ore.xml
Loading inputs                                    OK
Requested analytics                               CASHFLOW,NPV
Pricing: Build Market                             OK
Pricing: Build Portfolio                          OK
Pricing: Cashflow Report                          OK
Pricing: NPV Report                               OK
Writing reports...                                OK
run time: 0.290000 sec
ORE done.
```

```text
$ python -m ingot Input/ore.xml
INGOT Priced 2 trade(s); wrote requested reports.
```

Both exited 0 with empty stderr. INGOT also writes the configured `Output/log.txt`
after successful valuation. It is clearly marked as an INGOT run log and records
completion and requested report names; it does not imitate ORE's timestamped
engine trace.

The fresh native output directory contained ten files:

| Native ORE file | INGOT after this CLI change | Status |
| --- | --- | --- |
| `npv.csv` | `npv.csv` | Two data rows; header order and all row values matched exactly in this run. |
| `flows.csv` | `flows.csv` | 308 data rows; all 27 ordered column names matched. `AccruedAmount` differs in 266 cells only by signed-zero spelling; `PresentValue` and `PresentValue(Base)` each differ in 64 rendered cells, with maximum absolute difference `2.3001121008e-9`. |
| `log.txt` | `log.txt` | Same configured filename and output directory; the content remains INGOT-specific and shorter. |
| `dividends.csv` | — | Not emitted by the supported INGOT path. |
| `fixings.csv` | — | Not emitted by the supported INGOT path. |
| `marketdata.csv` | — | Not emitted by the supported INGOT path. |
| `pricingstats.csv` | — | Not emitted by the supported INGOT path. |
| `runtimes.csv` | — | Not emitted by the supported INGOT path. |
| `todaysmarketcalibration.csv` | — | Not emitted by the supported INGOT path. |
| `todaysmarketcalibration_cashflows.csv` | — | Not emitted by the supported INGOT path. |

### Scope of this recorded comparison

The seven absent sidecars were not reproduced as placeholders. The recorded
signed-zero rendering differences and small PV text residuals remain explicit.
INGOT's log records its own outcome and configured reports, not native ORE's
detailed engine trace. This raw Example 51 run establishes only its stated
report contract, not every ORE analytic or sidecar.

The native output inventory and CSV comparison above came from generated files
in the temporary run roots after both calculations completed. They are
diagnostics only and are not runtime inputs or checked-in baselines.

## Pinned Example 51 launcher acceptance

`tests/integration/test_pinned_example51_launcher.py` archives only the pinned
Example 51 launcher, helper, `Input/`, and shared `Examples/Input/` from the
source commit. It confirms the copied tree starts without `Output/` or
`ExpectedOutput/`, leaves `ORE_EXAMPLES_USE_PYTHON` unset, and places an INGOT
shell wrapper at the helper's first relative executable candidate,
`Examples/App/build/ore`. The wrapper executes `python -m ingot`; it does not
print native ORE identity or timing lines.

The unchanged launcher completes successfully. Its helper calls
`get_times("Output/log.txt")`, which searches only for the native
`ValuationEngine completed` marker. The INGOT log does not contain that marker,
so the helper prints its “Get times” heading and no timing values. This is an
unsupported timing field and remains explicitly absent; the test does not add
a fake marker. The helper's executable-discovery message says “Using ORE
executable” for any file it finds at that fixed path, including the local
wrapper; the wrapper's actual valuation output identifies INGOT.

After the launcher exits, the test calls the same helper's
`get_output_data_from_column` reader against generated `npv.csv` and
`flows.csv`. It parses two finite NPV values and 308 finite flow amounts. The
helper imports Matplotlib and pandas at module load; both are available in the
validation environment, and no plotting function is called. Run this focused
acceptance check with:

```sh
python -m pytest -q tests/integration/test_pinned_example51_launcher.py
```

## Output planning before valuation

Before a supported ordinary route starts valuation, the CLI builds and validates
the full set of destinations it will publish. Generic pricing plans each active
NPV or cashflow filename. The MinimalSetup route plans the configured
deterministic reports, enabled market-calibration reports, configured
simulation cube and scenario files, fixed XVA and exposure reports, and the
route's generated manifest. With simulation disabled, it plans
`ingot_minimal_setup_manifest.json`; with simulation active, it plans the
compatibility XVA, cube, and exposure diagnostics. These are filenames the
route actually writes. Unsupported analytics and unknown report configurations
fail closed rather than receiving placeholder files.

The CLI rejects collisions between the log and any configured or generated
report, including case-only filename differences. It also rejects report names
that are not plain filenames, output roots outside the ORE case directory, and
log paths outside `outputPath` after resolving symlinks. A nested log path is
allowed when it remains inside the output folder. These checks happen before
valuation and before any existing destination can be replaced. MinimalSetup
dispatch resolves its relative input files from the same XML case root, even
when the command is launched from another working directory.

The generic CSV writer restores the previous files on
a recoverable replacement failure. Each file is replaced separately. A
concurrent reader can see intermediate filenames or a mixture of generations.
Serialize readers and writers if a consumer needs a consistent set. The
original-report routes have the separate receipt protocol below.

## Original report generation receipt

The original-ORE report routes publish
`ingot_original_report_manifest.json` on **every** committed report
generation, including complete runs. Its v2 schema retains request coverage,
source identity, completeness, errors and artifact metadata, and records
`generation_id`, `computed_report_files` and SHA-256 digests of exactly the
current report bytes. Native report filenames and ordinary CLI exit codes
remain unchanged.

Reusing an `outputPath` retires obsolete outputs only when the preceding v2
receipt owns those filenames and the files still match their recorded
digests. A user-modified file or symlink is not removed and appears in
`retained_unowned_report_files`; consumers must use the current receipt's
computed filenames, not infer coverage from other files in the directory.
An unmanifested output or legacy v1 receipt has no content-verified
ownership, so unrelated or legacy files are preserved. Explicitly
requested current report destinations may still replace existing regular
files.

Publication stages all new contents before modifying destinations and
uses a transaction reservation to prevent concurrent publishers. The old
receipt is moved aside before any report changes; the new receipt is
installed last. Recoverable publication failures restore the previous
generation, including previously existing current-target files. A computed
failure (with an empty or partial report bundle) commits a new incomplete
receipt and retires its predecessor's obsolete owned reports. If an
unrecoverable filesystem failure interrupts rollback or the process is
terminated mid-publication, an uncommitted staging directory and reservation
may remain; no complete receipt is exposed for a mixed generation. Such a
reservation is not automatically removed by a later publisher.
