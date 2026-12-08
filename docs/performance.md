# Performance: matched workload, not a marketing speed claim

INGOT's performance target is **economic correctness first, then less work**.
Profile the actual expensive phase, remove repeated construction and scalar
transport where possible, and compare the same model, calendars, input
quotes, seeded paths and outputs before quoting a speedup.

## 84 swaps × 1,024 paths × 243 dates (8 December 2026)

This is the raw-only, five-netting-agreement **unsecured swap projection**
of the [gross-offset stress fixture](gross-offset-portfolio-stress.md). It is
not the full heterogeneous 128-trade active-CSA/exercise book. The calculation
includes source market assembly, IR/FX calibration, correlated path generation,
conditional marks, deflation, static credit and trade/netting exposure and XVA.
It does **not** time report serialization, native ORE startup or a CSV oracle
comparison. All runs use the same source and 20,901,888 mark entries (including
t0 on all paths); no traded instrument or simulated path was removed to gain
performance. Single measured process runs on the same Mac Studio, with timings
isolated from other heavy test workloads. Times are not statistical estimates.

| Exact benchmark checkpoint | Change | Core elapsed | Peak RSS | Speed vs baseline |
| --- | --- | ---: | ---: | ---: |
| `6f93d58` | Before optimization | 112.318 s | 3.249 GiB | 1.00× |
| `52d4cec` | Prepared/cached moving curves; dense immutable cube and vectorized deflation/storage | 32.671 s | 1.562 GiB | 3.44× |
| `cd44eeb` | Second optimization wave; geometry and valuation reuse plus faster fitted FX basket | 15.148 s | 1.417 GiB | 7.41× |

The second-wave row is a **measured candidate** on its stated source
revision, not a claim that a subsequently repaired/reviewed or merged revision
has been benchmarked. The first-wave integrated candidate `0de5f0a` additionally
fixed the exact compact-cube diagnostic comparison and passed its 2,383-unit
suite; its regression result is separate from the timed `52d4cec` run.
At 128 paths, the cache-only paired run completed 73.460 s → 21.957 s,
with the same raw, stored, profile and XVA values.

### What improved

The inclusive phase measurements below overlap: for example, market and
calibration steps may be called by a larger mark-building method. Do not sum
parent and child durations as if they were disjoint.

| Phase | Baseline | First wave | Second wave |
| --- | ---: | ---: | ---: |
| Market assembly | 4.91 s | 4.81 s | 4.89 s |
| FX calibration basket fits | 5.21 s | 5.12 s | 0.45 s |
| Conditional portfolio mark valuation | 81.06 s | 11.78 s | 4.94 s |
| Deflation | 2.65 s | 0.03 s | 0.04 s |
| Net and trade exposure aggregation | 9.92 s | 7.45 s | 1.32 s |

Moving conditional-curve queries used to dominate this stress, particularly
when economically identical date/curve geometry was rebuilt repeatedly.
Prepared day-count/node interpolation and bounded compatible reuse cut this
work. Read-only contiguous float64 cube ownership avoids millions of boxed
Python scalar copies; vectorized one-time deflation and storage preserve
native precision. Remaining optimizations must retain source identities,
clock branches, path ordering, full exposure statistics and report accuracy.

### Numerical and provenance checks

The benchmark receipts compare raw and stored arrays as C-order float64
bytes; for all three 1,024-path checkpoints these SHA-256 digests are
identical:

| Observed quantity | Digest |
| --- | --- |
| Raw mark cube | `8ff863cfe54d924b58df29ddc96cec537644e1cb2fef102c0d6abc35c7ceec80` |
| Stored deflated cube | `6b9a7a628b0f057e51f7b212bd45c68768a10cc916b916397e0e3757a84daca4` |
| Netting EPE/ENE/PFE | `9aa0a09978547674aeebe6234c2358a0b2bf8946ad5d06cabdb60595483055aa` |
| Trade EPE/ENE/PFE | `dbc7975aa3234d99203591d71f32501558a585e793f14017fa212c2922f46180` |

All input SHA-256 identities and per-netting CVA/DVA values are also unchanged.
The actual selected `ore.xml` digest is
`094369469e932e0c8df6c7782a5944eb6aef793c48681484e9b72e18ce5fb89e`;
portfolio digest is
`b9f2e0f3d1b5f04da06f9b9088cb5b5f3dea6e394b32de434291d77bf4d3d80d`.
The run uses independently constructed raw source inputs, not saved native
values. This is bitwise **INGOT-to-INGOT** regression under identical inputs;
[native validation](gross-offset-portfolio-stress.md) was a separate earlier
128-path source comparison.

The original local machine receipts (`baseline1024.json`, `compact1024.json`,
`wave2-1024.json`, and paired 128-path receipts) contain phase call counts, all
source hashes, raw/stored/profile digests, exact XVA and RSS bytes. For a new
measurement, use the same source case and record the exact checkout/hash;
recompute outputs independently and compare them before reporting elapsed time.
The historical summaries are recorded here for readers; they are not consumed
by runtime calculations.

## Other evidence and boundaries

- Deterministic pricing already benefits from using QuantLib in coherent
  contexts. A single-trade comparison is not a representative end-to-end
  XVA performance measurement. See [Example 51](cli-compatibility.md).
- [PythonORE microbenchmarks](fast-validation.md#analytic-checks-and-performance)
  measure matched 1F LGM numerics and conditional bond queries, not arbitrary
  products, native C++ ORE or file-based XVA.
- [Stress validation](gross-offset-portfolio-stress.md) includes earlier
  full CLI report runs under concurrent workload. It is not a controlled
  core-only comparison with the table above.
- The [unit suite](parallel-unit-tests.md) uses isolated processes to avoid
  global QuantLib state interference. A faster unit-test suite is not a
  faster valuation engine.
- PyTorch/AAD, 8,192-path stress memory, full 128-trade mixed CSA/exercise
  integration, and general production throughput are not established by
  these timings. Do not average chunk quantiles or weaken economic tolerances.
