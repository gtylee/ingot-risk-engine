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

## Which check-ins require hosted CI?

The CI workflow starts on a push or pull request. Its cheap source classifier
compares exact Git trees before scheduling the existing required unit,
integration and CPU Torch jobs. Verified demonstration-notebook, documentation
and raster-only changes skip those expensive jobs; their original check names
remain in the workflow and GitHub reports a job-level skip as success. We do
not use workflow-level path filters, which can leave required checks pending.

An eligible lightweight check-in can contain:

- Regular UTF-8 changes/additions to the root README, the notebook README
  or Markdown under docs.
- Recognized raster images (PNG, JPEG, GIF, WebP) under docs, notebooks or
  assets.
- New or modified regular files under `notebooks/` with the `.ipynb` extension,
  matching the bounded version 4.5 markdown/code notebook structure. The
  classifier parses JSON and checks cell IDs, code/markdown layouts,
  execution counts and outputs. Code cells, source, notebook metadata,
  order and stored execution outputs are intentionally allowed to change.
  Nothing in a notebook is executed by this classifier. Unsupported/raw
  cell layouts or older notebook versions require full CI.

Demonstration notebooks are not part of the required engine tests. Their
executable cells should be rerun locally with the intended dependencies
and stored outputs checked before review, or validated separately as
appropriate. A lightweight classification is not an execution receipt
or an assertion that the notebook's new financial calculations are correct.

Engine code, scripts, tests, fixtures, dependencies, workflow files,
unfamiliar paths (including Python scripts under notebooks), malformed or
oversized notebooks (over 16 MiB), deletions, renames, symlinks and mode changes
all run full CI. Missing history, Git errors, a failed classifier, a
new/forced branch or an unproven comparison also require full CI. In particular,
a first push to a new feature branch has no comparable previous commit and
can conservatively run full CI; its notebook-only PR can still use the cheap
path after the policy is on main. Main's subsequent ordinary notebook-only
merge push can also use the cheap path.

For PRs, the classifier checks both the change from the unique merge-base
to the PR head and the actual two-parent tested merge tree against the exact
event base. A stale notebook-only PR no longer appears to revert unrelated
engine changes already on the base; a code difference introduced by the
branch or in the tested merge still runs full CI. Missing or ambiguous
merge-base or a mismatched tested merge reference runs full CI. The small
classifier is read from the event base revision, not the proposed checkout;
introducing or changing it requires ordinary CI.

Manually choosing Run workflow always enables all standard jobs. The separate
full original source-dispatch option remains opt-in as described below. The
classifier is a CI scheduling optimization, not a substitute for required
checks or review of source/workflow changes.

## Reproduce CI's pinned ORE fixtures

The unit suite includes source-backed numerical regressions. The public
[ORE Engine repository](https://github.com/OpenSourceRisk/Engine) supplies the
exact source data used by those tests; no private checkout or native binary is
required. CI checks out commit `0b2fc17a0baa908f883808edb7b250f8c262d783`,
a public ancestor of the original historical ORE pin. To prepare the same
corpus locally:

```sh
git clone --filter=blob:none --no-checkout https://github.com/OpenSourceRisk/Engine.git /tmp/ingot-ore-fixtures
python scripts/stage_test_sources.py --ore-repo /tmp/ingot-ore-fixtures
```

The script extracts only the manifest-listed public Git blobs into
`.test-sources/` (or an explicit new `--output` directory). It verifies
all 374 raw source and 12 recorded reference file digests against
`tests/fixtures/ore_source_manifest.json`. The historical PythonORE
MinimalSetup `default`-market selector is reconstructed from the public
entrypoint and verified against its original SHA-256. All other source files are extracted unchanged from the public pin. The
public Products portfolio is not the later private historical Products
variant; wider-currency native comparisons use their own exact historical
checkout instead. Unused private-only PythonORE examples are not required.
Recorded public `ExpectedOutput` reports
are kept in a separate tree; they are historical diagnostic evidence, not
fresh native runs or runtime inputs.

Install the test extras (including matplotlib and pandas, imported by the
unchanged ORE example launcher) with `python -m pip install -e ".[test]"`.
For a non-default destination, set `INGOT_TEST_SOURCE_ROOT` to the staged
directory before running tests. A configured corpus requires a matching
receipt; CI also runs a full digest recheck. The fresh independent native
oracle remains separately opt-in with the pinned historical Git checkout and
compatible executable. No native oracle is executed merely by staging data.

## Parallel unit run

The standard-library runner starts one isolated pytest process per test module.
A dynamic worker queue starts the longest previously measured modules first and
feeds the next module to whichever worker finishes. On a first run, collected
node counts estimate file cost until timing data is available. Each module gets
its own temporary/output directory, and BLAS/OpenMP libraries are limited to
one thread per process. The default worker limit is the smaller of 24 and the
detected logical CPU count.

Hosted CI splits the unit suite into four deterministic module partitions.
Each independent Ubuntu runner uses at most two module workers, matching that
runner's available CPU allocation. The partitioner uses longest-processing-time
first bins from a duration profile when one is supplied, then uses collected
test-node counts for modules without a profile entry. Every runner collects the
same suite, but executes only its assigned modules; the stable `fast-unit`
required check validates all four receipts, unique module and test-node
coverage, and successful outcomes before reporting success. Missing, failed or
cancelled shard receipts fail the aggregate check. Integration now runs beside
the unit shards after classification; it has its own unchanged required check
and uses isolated runner state, so it does not rely on unit test results.

Four two-worker runners raise the unit lane's maximum concurrent allocation
from two to eight vCPUs and can approach four times the unit runner-minute cost,
plus repeated dependency and fixture setup. The expected critical path depends
on the heaviest partition and the slowest indivisible test module. Saved PR #24
per-module receipts were not available in this checkout; until a hosted receipt
is available, partition balance uses collected test counts as its duration
estimate. The existing 24-worker Mac run in this document shows several
single-module tests over 180 seconds, so this change does not promise that the
whole suite will fit under a 180-second critical-path target. If execution were
CPU-bound and partitions had equal duration, the unit execution phase could
approach one quarter of the prior two-worker lane; module-level floors and
repeated setup make the real reduction smaller. Compare the first hosted
four-shard receipts with the previous required-check duration before treating
that ideal ratio as an observed speedup.

Run the unit gate with 24 workers on the 24-logical-core Mac Studio:

```sh
python scripts/run_unit_tests_parallel.py --workers 24 --output-dir /tmp/ingot-unit-shards tests/unit
```

The output directory must be new. To profile a run and use its measured
module times for a later run:

```sh
python scripts/run_unit_tests_parallel.py --workers 24 --output-dir /tmp/ingot-unit-shards tests/unit
python scripts/run_unit_tests_parallel.py --workers 24 --profile-in /tmp/ingot-unit-shards/module-durations.json --output-dir /tmp/ingot-unit-shards-profiled tests/unit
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

For the additional eleven original raw entrypoint dispatch checks, choose
`full_original_dispatch` when manually running the CI workflow, or set
`INGOT_ORIGINAL_CLI_SOURCE=1` on the local integration command above. This
source-only gate can take several minutes and remains opt-in, as before;
it neither starts native ORE nor requires private source data.

For an explicitly authorized native parity run, configure the separate native ORE executable and invoke the appropriate opt-in pytest directly. The native-only smoke test below does not require the historical PythonORE source; the complete parametrized three-engine comparison does (see [validation infrastructure](validation-infrastructure.md)). INGOT uses its own installed Python source. The parallel runner deliberately
strips `INGOT_NATIVE_ORACLE`:

```sh
INGOT_NATIVE_ORACLE=1 INGOT_PINNED_ENGINE_SOURCE=/path/to/historical/ORE \
  INGOT_ORE_EXECUTABLE=/path/to/ORE \
  python -m pytest tests/integration/test_native_oracle.py -k unavailable_pythonore
```

## Current verification checkpoint

At exact local engineering candidate `cf3b9b35edf07e100d762d419b3926ebaa76918c`,
the portable 24-process unit run collected 2,861 outcomes across 300
modules: **2,720 passed, 141 expected skips, no failures**. Collection
4.403s, execution 136.924s; total **141.327s**, within the 180s target.
The final validator-only candidate `5d535c6` passed its four additional
focused checks. The optional real CPU Torch suite passed 370 tests; the
non-native integration lane passed six, with 111 opt-in skips. Architecture
findings were zero.

The ordinary hosted CI job deliberately installs `.[test]` without Torch;
an independent optional CPU Torch job exercises the selected AAD/backend
tests with `.[aad,test]`. A local pass is not a hosted CI result, nor a
native ORE parity claim.

## Historical timing evidence and target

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
