# Test suites and parallel runs

## Suite boundaries

- `tests/unit/` is the fast unit and regression gate. It includes numerical
  regressions and does not set `INGOT_NATIVE_ORACLE`.
- `tests/integration/` contains end-to-end checks. The parallel runner always
  removes `INGOT_NATIVE_ORACLE`, so native ORE parity tests remain skipped in
  this lane.
- Native ORE parity is an explicit, separately configured run. It can use
  native executables and takes longer; it is not part of the fast gate.

The repository's ordinary `python -m pytest` command uses pytest's importlib
mode so duplicate test module names do not collide. It also adds `src/` and the
provenance test helpers to the import path. No optional pytest plugin is needed.

## Parallel unit run

The standard-library runner starts one isolated pytest process per test module.
A dynamic worker queue starts the longest previously measured modules first and
feeds the next module to whichever worker finishes. On a first run, collected
node counts estimate file cost until timing data is available. Each module gets
its own temporary/output directory, and BLAS/OpenMP libraries are limited to
one thread per process. The default worker limit is the smaller of 24 and the
detected logical CPU count.

Run the unit gate with 24 workers on the 24-logical-core Mac Studio:

```sh
python scripts/run_unit_tests_parallel.py --workers 24 --output-dir /tmp/ingot-unit-shards tests/unit
```

The output directory must be new. To profile a run and use its measured
module times for a later run:

```sh
python scripts/run_unit_tests_parallel.py --workers 24 --output-dir /tmp/ingot-unit-shards tests/unit
python scripts/run_unit_tests_parallel.py --shards 24 --profile-in /tmp/ingot-unit-shards/module-durations.json --output-dir /tmp/ingot-unit-shards-profiled tests/unit
```

The run writes `summary.json`, a full collected-node list, one log per module,
and `module-durations.json`. The report records the source commit and dirty
paths. The profile records each module's full subprocess wall time for later
scheduling; the logs also include pytest setup, call, and teardown durations.
Pytest displays two decimal places, so events rounded to `0.00s` receive a
0.0025-second weight estimate.

Run non-native integration checks separately:

```sh
python scripts/run_unit_tests_parallel.py --workers 1 --output-dir /tmp/ingot-integration-shards tests/integration
```

For an explicitly authorized native parity run, configure the ORE and INGOT
native executables and invoke pytest directly. The parallel runner deliberately
strips `INGOT_NATIVE_ORACLE`:

```sh
INGOT_NATIVE_ORACLE=1 python -m pytest tests/integration
```

## Timing evidence and target

A previous full run on a risk branch completed 1,213 passed and 11 skipped
in 1,093.17 seconds. A historical 12-process run on 1,211 nodes (1,200 passed
and 11 skipped) used equal-sized groups of about 101 nodes: shard wall times
ranged from 9.18 to 280.04 seconds. The slowest and fastest shards differed by
about 30 times. The slow groups combined trade-validation/calibration files,
cashflow tests, and scenario-pricing/simulation files; old logs lack per-module
timing, so they do not identify each module's individual share. These are
historical results, not timings from the candidate at `acce6a0`.

The integrated candidate at `886aa0cf4768dad12e249f0cbeeabed73f45bc72` ran
1,250 unit tests across 161 modules: all 1,250 passed with 24 workers on 24
logical CPUs. Collection took 1.925 seconds; module execution took 229.054
seconds, for 230.979 seconds combined. The worktree was clean and the runner
reported native execution disabled. The 180-second target was missed.

Three individual modules exceeded 180 seconds:
`tests/unit/scenario_pricing/test_minimal_setup_xva.py` (219.557 seconds, 4
passed), `tests/unit/exposure/test_minimal_setup_xva.py` (210.254 seconds, 9
passed), and `tests/unit/scenario_pricing/test_exposure_ccs_paths.py` (199.415
seconds, 6 passed). Module-level scheduling cannot run tests within one file
in parallel; these three files set the floor for this worker design.

The separate non-native integration run collected 14 tests: 3 passed and 11
native-gated tests skipped. Collection took 0.149 seconds and module execution
took 0.133 seconds with one worker. The architecture gate passed with 0 current,
0 new, and 0 stale findings.
