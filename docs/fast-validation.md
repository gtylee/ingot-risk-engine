# Fast validation and PythonORE comparisons

`src/ingot/validation/fast/` contains versioned result records, report schemas, and analytic checks. It is not imported by INGOT's valuation path. The NPV and cashflow schemas use the ordered fields emitted by `ingot.reports.ore_csv`; units and per-field tolerances are explicit and inherited from `scripts/compare_native.py::REPORTS`. The gate does not infer numeric columns or use a fallback tolerance. A changed header, including a new numeric field, fails. Identity keys preserve numeric-looking trade IDs as exact identifiers; missing, changed, or duplicate keys fail. Row order is immaterial.

## PythonORE reference lanes

`scripts/compare_pythonore.py` runs one source lane per invocation:

- `--lane historical`: PythonORE `e2dff507ce68d30a8f23aa067f4a7112270bf635`
- `--lane current` (default): PythonORE `79525e96ba022b4a15893132bcf72ef634cf1c9d`

Each lane must be checked out at its exact full hash. The default run compares six supported single-swap fixtures: `minimal_eur_swap`, `eur_ois_bootstrap`, and the four `validation/swap_*` cases. Add `--case` to select cases. Run the pinned Python 3.12.13 / QuantLib 1.44 environment with:

```sh
PYTHONPATH=src /private/tmp/pythonore-venv/bin/python scripts/compare_pythonore.py --lane current
```

For every engine, the runner stages a fresh raw `Input/` tree, rejects symlinks and path escapes, resolves declared setup and active-analytic file dependencies, and hashes the staged inputs. It hashes effective importable source files (including untracked files), runner, contracts, adapters, outputs, commits, dirty status, commands, dependencies, and runtime settings. Python virtual-environment interpreter paths are preserved instead of resolved through their symlinks. Native ORE is never invoked; generated or expected outputs never enter runtime inputs.

Statuses aggregate by severity independent of case order: `PASS < UNSUPPORTED < DIAGNOSTIC_ONLY < ENVIRONMENT_BLOCKED < EXECUTION_FAILURE < FAIL`. An unsupported unrelated case cannot hide a failure in a supported case. A supported case raising `NotImplementedError` is a regression `FAIL`. Schema and numeric mismatches also fail.

## Current six-swap gate

At PythonORE commit `79525e96ba022b4a15893132bcf72ef634cf1c9d`, all six process pairs exited successfully and passed the exact schema, row identity, and baseline per-field numeric tolerance gates. Combined cashflow coverage is **261 rows**:

| Case | NPV rows | Cashflow rows | Gate |
| --- | ---: | ---: | --- |
| `minimal_eur_swap` | 1 | 60 | PASS |
| `eur_ois_bootstrap` | 1 | 60 | PASS |
| `swap_2y_payer` | 1 | 6 | PASS |
| `swap_5y_receiver_spread` | 1 | 15 | PASS |
| `swap_10y_payer_spread` | 1 | 30 | PASS |
| `swap_30y_receiver` | 1 | 90 | PASS |

The largest NPV absolute residual was `3.6103006095800083e-7`, within the declared `5e-7` tolerance. Maximum cashflow residuals included PV `5.238689482212067e-10`, coupon/fixing value `2.91751e-11`, accrual `4.4444e-11`, and discount factor `4.94301e-11`; each passed its explicit field tolerance. Payer and receiver signs are compared as emitted, without normalization.

The simulation smoke check compares the real INGOT `LGM1F.zeta` implementation with PythonORE's `LGM1F.zeta` and the independent formula `alpha² t / scaling²`. At alpha `0.2`, time `1.5`, scaling `1.1`, all returned `0.049586776859504134` and the gate passed. The former Euler OU stand-in has been removed.

The historical lane was also run independently for the minimal EUR swap and passed its 60-flow gate. Historical and current results are kept in separate JSON runs, not combined into one reference sample.

## Imported raw XML seeds and provenance

The six directories under `tests/fixtures/fast_validation/pythonore_ported/` are **imported seeds**, not runnable validation cases. Their manifest includes the original entrypoint, dependency closure, PythonORE and ORE commit pins, per-file SHA-256, and a separate runnable matrix. Their coverage is EUR swap, EUR swaption, GBP/USD forward, cap/floor/collar, mixed rates/FX without CSA, and active CSA with sticky-date 2W MPOR. CSA/MPOR remain future-gated.

Of the 53 files imported from the pinned PythonORE case set, 46 match ORE commit `bf423b2bfe863914618ff8062a28c58038a0d0ab` byte for byte and are attributed under [the included ORE license text](third-party/ORE-LICENSE.txt). Seven custom or modified PythonORE files do not match that ORE commit. They are marked `UNRESOLVED_LOCAL_ONLY` with hashes in the manifest and must not be published until redistribution rights are resolved. Additional files in the fixture directories are exact ORE source dependencies required to close the raw inputs.

## Analytic checks and performance

The tests cover `H(t)`, actual LGM zeta, bond/numeraire reciprocity, FX carry, numeric-key mutations, missing/duplicate rows, currency changes, unknown report fields, unsafe paths, symlinks, severity aggregation, and fixture dependency closure.

`scripts/benchmark_pythonore.py` reports cold subprocess startup separately from five warmed batches of INGOT `LGM1F.zeta` evaluations. It records exact evaluation count, time grid, volatility knots, median, range, Python allocation, machine, thread settings, source hash, and command. It is diagnostic only and makes no engine-speed claim: PythonORE and INGOT equal workloads and full work dimensions have not been benchmarked together. Peak memory uses `tracemalloc` and does not include all native allocations.

## Test results

Using `/private/tmp/pythonore-venv/bin/python` (Python 3.12.13, QuantLib 1.44) with `INGOT_NATIVE_ORACLE` unset, the full suite passed: **84 passed, 11 native tests skipped**. The scoped fast suite passes independently. No C++ ORE run was performed. Calibration, CSA integration, native parity, native memory, and full pathwise simulation parity remain outside this harness.
