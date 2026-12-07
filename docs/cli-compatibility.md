# Command-line compatibility

INGOT accepts the ordinary ORE entrypoint as one positional XML path. It keeps
its own name and version and reports unsupported or incomplete work as a
failed process status. The checked-in CLI tests cover missing and extra
arguments, version and hash switches, the native `--help` behavior, invalid
XML, working-directory-relative paths, configured output names, and the actual
Python module entrypoint on the raw Example 51 input.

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

INGOT follows that channel and status. Its usage names INGOT, version output is
`INGOT version 0.1.0`, and `--help` remains an input path to match the native
surface. For `--hash`, this Python build says that no source hash is embedded;
it does not print an ORE version or claim an unavailable revision.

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
engine trace. INGOT rejects a configured `logFile` containing `..` so the run
log stays below `outputPath`; this check happens before valuation.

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

### Integration checklist for report owners

- Decide whether the seven absent data and pricing sidecars are in scope for an
  ordinary Example 51 request. The CLI does not create placeholder files.
- Review the 266 signed-zero `AccruedAmount` renderings and the 64 small
  present-value text differences in each PV column. This CLI change does not
  alter cashflow schemas, calculations, or numeric formatting.
- If ORE-style detailed logs are required, define the log-field contract and
  owner. The new log only records the INGOT command outcome and configured
  report names.
- Keep the observed parity bounded to this raw Example 51 run. It does not
  establish support for other ORE analytics or report sidecars.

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
/private/tmp/pythonore-venv/bin/python -m pytest -q tests/integration/test_pinned_example51_launcher.py
```

The CLI resolves `outputPath` from the same XML case root as the report reader,
even when invoked from another working directory. Before valuation it also
rejects output roots that resolve outside that case directory, including
existing ancestor symlinks; log destinations that resolve outside
`outputPath` or collide with an active report are rejected before report files
can be written or replaced.
