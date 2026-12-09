# Independent native validation and historical comparisons

The normal [portable fixture and unit gate](parallel-unit-tests.md)
requires neither a native ORE executable nor a historical PythonORE checkout.
Fresh native validation is an independent opt-in lane.

`scripts/compare_native.py` starts native ORE and INGOT in separate processes,
and attempts the separately configured historical PythonORE reference. Each
gets a fresh copy of only the fixture's `Input/` tree. Output and
ExpectedOutput trees are not copied. Historical PythonORE comparisons used
commit `e2dff507ce68d30a8f23aa067f4a7112270bf635`; this source is not a runtime
dependency or required for the native gate. The historical three-engine
runner uses its own comparison logic, not the reference's key-collapse or
provenance fallback. An unavailable PythonORE checkout leaves the native gate
independent.

The run manifest is parsed from every active `Analytics/Analytic` element in the raw `Input/ore.xml`. NPV and cashflow reports have declared row identities and a per-field numeric tolerance allowlist in `scripts/compare_native.py`. CSV headers must match in order. Keys must be unique and complete, row counts and identities must match, all declared numeric fields must meet tolerance, and every other field must match exactly. A newly introduced numeric report field without a declared tolerance becomes a diagnostic instead of silently passing. Unknown active analytic types are `UNSUPPORTED`.

The report records input hashes, generated output hashes, executable hashes and paths, version probes, commands, exit codes, pinned commits, dirty source state and hash, runtime versions, diagnostics, comparisons, and UTC time. The native gate compares native ORE to INGOT and is independent of PythonORE outcomes. PythonORE pair outcomes are reported separately as `ACCEPTED`, `DIAGNOSTIC_ONLY`, `UNSUPPORTED`, or `EXECUTION_FAILURE`; they cannot disable the native gate. Empty analytics manifests are rejected.

At baseline `66966e1`, all ten fresh fixtures pass the native ORE/INGOT gate; maximum NPV absolute error is `4.927987902192399e-7`. This includes `eur_cap_floor`, whose flow PV tolerances are `2e-7` for `PresentValue` and `PresentValue(Base)` and whose NPV tolerance is `5e-7`.

The persisted swap inputs in `tests/fixtures/validation/` add two payer and two receiver swaps at 2y, 5y, 10y, and 30y maturities. PythonORE fully matches three cases (`minimal_eur_swap`, `swap_5y_receiver_spread`, `swap_30y_receiver`). Both payer cases pass NPV checks but show sign-reversed cashflow `Amount` and `PresentValue` values; for example `swap_2y_payer` reports `-14194.4444` versus `+14194.4444`, and `swap_10y_payer_spread` reports `-50694.4444` versus `+50694.4444`. `eur_ois_bootstrap` has an observed NPV comparison of `-2690.682086` versus `-2958.967279` (absolute gap `268.285`). These are observed differences; no QuantLib-version cause is inferred. `multi_swap` reports `NotImplementedError: input-only rates pricing supports exactly one vanilla swap`; `fx_gbp_usd` and `gbp_usd_ois_bootstrap` report `NotImplementedError: input-only FX pricing supports exactly one trade`. `eur_cap_floor` reports `EngineRunError: ORE-backed Python parity run is missing required market inputs and would fall back to synthetic assumptions: missing_zero_curve:EUR`. PythonORE outcomes do not affect native gate acceptance. Exception extraction retains the exception line even when ordinary run logs follow it.

Run with the installed native executable:

```sh
INGOT_NATIVE_ORACLE=1 INGOT_ORE_EXECUTABLE=/path/to/ore \
  python -m pytest tests/integration/test_native_oracle.py -k unavailable_pythonore
```

Or run one case directly:

```sh
python scripts/compare_native.py --fixture tests/fixtures/minimal_eur_swap \
  --native-ore /path/to/ore --pythonore-root /path/to/optional/reference \
  --pythonore-python "$(command -v python)" \
  --provenance-output /tmp/minimal-eur-swap.json
```

Pass the actual historical checkout and its compatible interpreter for a three-engine comparison, or a nonexistent reference path for native-only acceptance. The complete historical parametrized pytest remains optional and expects those exact legacy outcomes. Reference files must never be copied under a run's `Input/` directory.
