# Fast validation and PythonORE comparisons

`src/ingot/validation/fast/` contains versioned records and analytic kernels for quick, reproducible checks. It is not imported by INGOT's valuation runtime. The kernels have explicit inputs: the closed form `H(t)=1-exp(-t)`, integrated one-factor variance `zeta(a,sigma,t)`, Gaussian bond price, reciprocal numeraire, covered-interest-parity FX forward, and a seeded Euler OU path generator. These targets are mathematical formulas, not values fitted from a reference run.

## PythonORE subprocess gate

Run `python scripts/compare_pythonore.py` for the ten established raw input cases, or add `--case minimal_eur_swap` to select one. The runner requires `/private/tmp/pythonore-e2dff507c` at commit `e2dff507ce68d30a8f23aa067f4a7112270bf635` and `/private/tmp/pythonore-venv/bin/python`. Each engine receives a fresh copy of only `Input/`; path traversal and absolute XML paths are rejected. The runner never invokes native ORE, reads expected output, copies an output/cache tree into inputs, or asks INGOT to use a reference. Every generated report is gated by ordered schema, identity keys, row multiplicity, exact nonnumeric fields, and declared numeric tolerance `atol=1e-12`, `rtol=1e-10`. Identity is trade ID for NPV and trade/leg/cashflow number for cashflows. Unknown analytics are `UNSUPPORTED`; process errors and unsupported functionality remain separate from numeric `PASS`.

Some historical PythonORE cases are known to be unsupported or divergent. The runner records each case outcome instead of converting those outcomes into a global parity claim. The ten inputs include payer and receiver swaps, EUR cap/floor, OIS bootstrap, multi-trade and FX cases. Single-trade FX is exercised where present and supported by both processes. Nonflat OIS, cap/floor, and multi-trade support are capability results, not inferred from a process exit alone.

Six additional raw XML acceptance seeds are in `tests/fixtures/fast_validation/pythonore_ported/`. Their manifest records original paths at the pinned PythonORE commit, product and analytics coverage, known INGOT support limits, and provenance. These cover a EUR swap and swaption, GBP/USD input-only case, cap/floor/collar, a mixed rates/FX portfolio without active CSA, and active CSA with sticky-date 2W MPOR. The CSA and MPOR material is future-gated. No output or expected-output files were copied. The pinned checkout has no license file or SPDX declaration, so the manifest flags these as internal review fixtures pending licensing review.

Current fixture gate matrix:

| Fixture | Raw XML parse | INGOT support | PythonORE execution | Numeric comparison |
| --- | --- | --- | --- | --- |
| EUR swap | PASS | Supported scope | PASS, four reports generated | FAIL at `atol=1e-12`, `rtol=1e-10` |
| EUR swaption | PASS | UNSUPPORTED | Not run | Not run |
| GBP/USD forward | PASS | Supported narrowly | Not run in this run | Not run |
| Cap/floor/collar | PASS | UNSUPPORTED | Not run | Not run |
| Mixed rates/FX, no CSA | PASS | UNSUPPORTED | Not run | Not run |
| Active CSA with 2W MPOR | PASS | Future-gated | Not run | Not run |

The minimal EUR case was rerun under Python 3.12.13 / QuantLib 1.44: both subprocesses exited 0 and produced reports. Strict numeric comparison failed without widening tolerances. The first NPV residual is `3.6103e-7` against a `1.33522e-7` tolerance. First cashflow failures are `Coupon`/`fixingValue` residuals up to `2.91747e-11` against `3.08873e-12`. This is a measured parity failure, not an environment block.

Analytic gate samples on this checkout: `H(1)=0.632120558828558`; `zeta(0.03,0.01,5)=0.000431969632197137`; Gaussian bond/reciprocal numeraire identity residual `1.11e-16`; covered-interest FX forward `1.23789473684211`. Seeded path repeatability passed for seed 17; the 4x5 sample path serialization hash was `eed7aace5c08893c498bc13db6c8a2558e09b897b47daf0c90c824db1aa03d30`. These validate analytic formulas and deterministic behavior, not ORE parity.

## Analytic and performance checks

The unit tests check the closed forms, numeraire reciprocal, FX carry identity, deterministic seed behavior, CSV mutation failures (missing/duplicate rows, schema, currency and order), unsafe paths, and unknown analytics. Simulation comparisons are only meaningful with matched RNG algorithm, seed, path order, and time grid; statistical estimates must be separately summarized with a five-standard-error gate. No pathwise parity is inferred from merely using the same seed.

`python scripts/benchmark_pythonore.py` reports an explicit warm-up plus five timed samples, median, range, peak Python allocation, workload dimensions, seed, machine and thread environment. It reports cold subprocess startup separately. Default bounded workloads span 1k/10k/100k paths, 12/60 dates and 1/10/100 nominal trade counts. Trade count is recorded but is not yet simulated in the kernel, so these timings are diagnostic and cannot support an engine speed claim. PythonORE benchmark parity is not yet implemented; correctness must pass on equal work before comparing speed. Peak memory uses `tracemalloc` and excludes native allocations.

Run only the fast validation tests with:

```sh
pytest tests/unit/validation_fast
```

No `INGOT_NATIVE_ORACLE` is needed. Under `/private/tmp/pythonore-venv/bin/python` (Python 3.12.13, QuantLib 1.44), full repository pytest passed: 81 passed, 11 native tests skipped. The isolated fast suite also passes. The older native comparison and oracle records remain historical and are not invoked here. Calibration, CSA integration, native parity, native memory, and full pathwise simulation parity are outside this fast harness.
