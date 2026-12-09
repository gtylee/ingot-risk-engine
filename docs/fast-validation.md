# Fast validation and PythonORE comparisons

> **Checkpoint evidence.** This note preserves the recorded scope, results and limitations of its stated implementation revision; later work may have superseded individual blockers. See [current status](current-status.md) for today’s supported scopes.

`src/ingot/validation/fast/` contains versioned result records, report schemas, and analytic checks. It is not imported by INGOT's valuation path. The NPV and cashflow schemas use the ordered fields emitted by `ingot.reports.ore_csv`; units and per-field tolerances are explicit and inherited from `scripts/compare_native.py::REPORTS`. The gate does not infer numeric columns or use a fallback tolerance. A changed header, including a new numeric field, fails. Identity keys preserve numeric-looking trade IDs as exact identifiers; missing, changed, or duplicate keys fail. Row order is immaterial.

## PythonORE reference lanes

`scripts/compare_pythonore.py` runs one source lane per invocation:

- `--lane historical`: PythonORE `e2dff507ce68d30a8f23aa067f4a7112270bf635`
- `--lane current` (default): PythonORE `79525e96ba022b4a15893132bcf72ef634cf1c9d`

Each lane must be checked out at its exact full hash. The default run compares six supported single-swap fixtures: `minimal_eur_swap`, `eur_ois_bootstrap`, and the four `validation/swap_*` cases. Add `--case` to select cases. Run the pinned Python 3.12.13 / QuantLib 1.44 environment with:

```sh
PYTHONPATH=src python scripts/compare_pythonore.py --lane current \
  --pythonore-root /path/to/pinned/reference \
  --pythonore-python "$(command -v python)"
```

For every engine, the runner stages a fresh raw `Input/` tree, rejects symlinks and path escapes, resolves declared setup and active-analytic file dependencies, and hashes the staged inputs. It hashes effective importable source files (including untracked files), runner, contracts, adapters, outputs, commits, dirty status, commands, dependencies, and runtime settings. Python virtual-environment interpreter paths are preserved instead of resolved through their symlinks. Native ORE is never invoked; generated or expected outputs never enter runtime inputs.

Statuses aggregate by severity independent of case order: `PASS < UNSUPPORTED < DIAGNOSTIC_ONLY < ENVIRONMENT_BLOCKED < EXECUTION_FAILURE < FAIL`. An unsupported unrelated case cannot hide a failure in a supported case. A supported case raising `NotImplementedError` is a regression `FAIL`. Schema and numeric mismatches also fail.

## Recorded six-swap gate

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

The six directories under `tests/fixtures/fast_validation/pythonore_ported/` are **imported seeds**, not runnable validation cases. Their manifest includes the original entrypoint, dependency closure, PythonORE and ORE commit pins, per-file SHA-256, and a separate runnable matrix. Their coverage is EUR swap, EUR swaption, GBP/USD forward, cap/floor/collar, mixed rates/FX without CSA, and active CSA with sticky-date 2W MPOR. CSA/MPOR were future-gated at this checkpoint; later source lanes are documented separately. The EUR swap product is supported, but its unmodified seed XML also requests active curves, simulation, and XVA analytics; a parser test confirms the fast path rejects that full request explicitly instead of stripping those analytics. Supported EUR swap NPV/cashflow pricing is exercised in the separate six-swap matrix.

`raw_eur_component_manifest.json` records a separate INGOT raw EUR single-curve scenario, with hashes for its seven input files. The raw orchestration tests directly verify its as-of date, EUR discount/forwarding mappings, four quoted zero rates, two observed fixings, single swap identity, and a finite deterministic scenario price. This is a component verification only; it does not assert PythonORE or native ORE parity, or generated ORE reports.

Of the 53 files imported from the pinned PythonORE case set, 46 match ORE commit `bf423b2bfe863914618ff8062a28c58038a0d0ab` byte for byte. Their original paths, commit, and hashes are recorded as provenance, alongside [the included ORE license text](third-party/ORE-LICENSE.txt); this manifest makes no independent claim about redistribution rights. Seven custom or modified files do not match that ORE commit. They are marked `UNRESOLVED_LOCAL_ONLY` with hashes and excluded from Git archive exports and Python source distributions pending rights review. Additional exact upstream files close the raw fixture dependency trees.

## Analytic checks and performance

The tests cover `H(t)`, actual LGM zeta, bond/numeraire reciprocity, FX carry, numeric-key mutations, missing/duplicate/empty reports, currency changes, unknown report fields, configured input/output root escapes, symlinks, empty-manifest severity, and fixture dependency closure.

`scripts/benchmark_pythonore.py` compares matched current PythonORE and INGOT 1F LGM scenario and conditional-bond workloads. INGOT uses the canonical `ContinuousCurveView`, with a flat 3% EUR discount function and log-linear-discount metadata. Calendar dates are generated first; each model time is then derived directly from the ACT/365F date difference and used unchanged by both engines. The report includes the full grid and scenario identity, piecewise model parameters, curve metadata, PCG64 seed/draw order, paths, and conditional-bond query maturities. It does not use `np.linspace` for unrelated times or claim the query count is portfolio trades.

All pathwise state, numeraire, and bond-price entries must pass `atol=1e-12`, `rtol=1e-10` on matched paths/order/grid before compute timings are reported. Each engine uses one warm-up and five uninstrumented timed runs. Cold import subprocess timing is separate. Memory is measured in a different worker process, with one warm-up and a separate `tracemalloc` run; `resource.getrusage(...).ru_maxrss` includes the interpreter and profiled compute. The report stores all timing samples, median/range, both memory measures, Python/NumPy/QuantLib versions, thread environment, source hashes, full pin, commands, parameters, and dimensions.

On macOS 26.5 arm64 with Python 3.12.13, NumPy 2.5.5, and QuantLib 1.44, the four bounded runs passed pathwise correctness. Here `PythonORE / INGOT` is the ratio of warmed compute medians; values below one mean a shorter PythonORE median for that workload.

| Paths | Dates including t=0 | Conditional bond queries | INGOT median (s) | PythonORE median (s) | PythonORE / INGOT | Peak RSS INGOT / PythonORE (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 12 | 1 | 0.000814 | 0.000368 | 0.452 | 38.4 / 37.7 |
| 10,000 | 60 | 10 | 0.040539 | 0.036673 | 0.905 | 109.4 / 97.0 |
| 100,000 | 60 | 1 | 0.104672 | 0.082264 | 0.786 | 303.2 / 223.4 |
| 1,000 | 60 | 100 | 0.100986 | 0.089335 | 0.885 | 86.3 / 86.0 |

Across the four runs, state paths matched exactly. The largest absolute numerical residual was `0.0654296875` in the numeraire arrays; the maximum error across all checked arrays used `0.03093%` of its declared tolerance. Cold import medians were 0.07901 s for INGOT and 0.07590 s for PythonORE. Peak RSS is from each separate memory worker, including its interpreter, warm-up, and profiled compute. These are workload-specific Python kernel measurements, not XML end-to-end or native ORE speed claims.

The seven unresolved imported files are each marked `export-ignore` in `.gitattributes` and exactly excluded in `MANIFEST.in`. Git archive verification omits all seven while retaining source-exact fixtures. A Python source distribution build could not be run because setuptools and `build` are not installed in the selected Python environment; the exact `MANIFEST.in` exclusions are present for setuptools builds.

## Test results

Using `python` (Python 3.12.13, QuantLib 1.44) with `INGOT_NATIVE_ORACLE` unset, the final full suite passed: **134 passed, 11 native tests skipped**. The hardened current lane again passed all six single swaps and 261 cashflow rows; the historical minimal EUR lane passed 60 rows. No C++ ORE run was performed. Calibration, CSA integration, native parity, and end-to-end XML pricing performance remain outside this harness.
