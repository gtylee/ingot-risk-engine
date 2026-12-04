# External three engine validation

`scripts/compare_native.py` is an opt in, external oracle runner. It starts native ORE, PythonORE, and INGOT in separate processes and gives each a fresh copy of only the fixture's `Input/` tree. Output and ExpectedOutput trees are not copied. Each run is completed before any generated report is opened for comparison. PythonORE runs from the detached source worktree `/private/tmp/pythonore-e2dff507c` at commit `e2dff507ce68d30a8f23aa067f4a7112270bf635`; the source checkout `/private/tmp/pythonorerunner-input-only-fx` remains untouched. Its `scripts/validation/native_example_coverage.py` and tests (including `tests/test_closeout_coupon_trace_diagnostic.py`) informed process isolation and diagnostic treatment; the comparison code is independent and does not reuse its key-collapse or provenance fallback behavior.

The run manifest is parsed from every active `Analytics/Analytic` element in the raw `Input/ore.xml`. NPV and cashflow reports have declared row identities and a per-field numeric tolerance allowlist in `scripts/compare_native.py`. CSV headers must match in order. Keys must be unique and complete, row counts and identities must match, all declared numeric fields must meet tolerance, and every other field must match exactly. A newly introduced numeric report field without a declared tolerance becomes a diagnostic instead of silently passing. Unknown active analytic types are `UNSUPPORTED`.

The report records input hashes, generated output hashes, executable hashes and paths, version probes, commands, exit codes, pinned commits, dirty source state and hash, runtime versions, diagnostics, comparisons, and UTC time. The native gate compares native ORE to INGOT and is independent of PythonORE outcomes. PythonORE pair outcomes are reported separately as `ACCEPTED`, `DIAGNOSTIC_ONLY`, `UNSUPPORTED`, or `EXECUTION_FAILURE`; they cannot disable the native gate. Empty analytics manifests are rejected.

At baseline `66966e1`, all six fresh fixtures pass the native ORE/INGOT gate, including `eur_cap_floor`. The cap/floor flow present-value tolerances are `2e-7` for `PresentValue` and `PresentValue(Base)`; NPV tolerances are `5e-7`. In the observed PythonORE runs, `minimal_eur_swap` passed, multi-trade cases were unsupported, `eur_ois_bootstrap` had a numerical diagnostic, and `eur_cap_floor` failed with `missing_zero_curve:EUR`. The recorded residuals and errors are observations; no QuantLib-version cause is inferred. Unsupported, diagnostic, and failed PythonORE results do not affect native gate acceptance.

Run with the installed native executable:

```sh
INGOT_NATIVE_ORACLE=1 pytest tests/integration/test_native_oracle.py
```

Or run one case directly:

```sh
python scripts/compare_native.py --fixture tests/fixtures/minimal_eur_swap \
  --native-ore /path/to/ore --provenance-output /tmp/minimal-eur-swap.json
```

Override PythonORE paths with `--pythonore-root` and `--pythonore-python`. Reference files must never be copied under a run's `Input/` directory.
