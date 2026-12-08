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
| `cd44eeb` | Second wave: geometry and valuation reuse plus faster fitted FX basket | 15.148 s | 1.417 GiB | 7.41× |
| `806111e` | Third wave: prepared QuantLib basis quotes, source dependency reuse, exact Sobol transport and row-vector reuse | **11.335 s** | 1.423 GiB | **9.91×** |

Each row is a measurement of its exact source revision. The first-wave
integrated candidate `0de5f0a` additionally fixed the exact compact-cube
diagnostic comparison and passed its 2,383-test regression; the exact third-wave
`806111e` checkpoint passed 2,433 tests (1 skipped, no failures) across 24 workers
and the architecture gate. Regression outcomes are separate from measurements.
At 128 paths, the cache-only paired run completed 73.460 s → 21.957 s,
with the same raw, stored, profile and XVA values.

### What improved

The inclusive phase measurements below overlap: for example, market and
calibration steps may be called by a larger mark-building method. Do not sum
parent and child durations as if they were disjoint.

| Phase | Baseline | First wave | Second wave | Third wave |
| --- | ---: | ---: | ---: | ---: | ---: |
| Market assembly | 4.91 s | 4.81 s | 4.89 s | 2.63 s |
| FX calibration basket fits | 5.21 s | 5.12 s | 0.45 s | 0.46 s |
| Conditional portfolio mark valuation | 81.06 s | 11.78 s | 4.94 s | 4.25 s |
| Deflation | 2.65 s | 0.03 s | 0.04 s | 0.04 s |
| Net and trade exposure aggregation | 9.92 s | 7.45 s | 1.32 s | 1.31 s |

Moving conditional-curve queries used to dominate this stress, particularly
when economically identical date/curve geometry was rebuilt repeatedly.
Prepared day-count/node interpolation and bounded compatible reuse cut this
work. Read-only contiguous float64 cube ownership avoids millions of boxed
Python scalar copies; vectorized one-time deflation and storage preserve
native precision. Remaining optimizations must retain source identities,
clock branches, path ordering, full exposure statistics and report accuracy.

### Numerical and provenance checks

The benchmark receipts compare raw and stored arrays as C-order float64
bytes; for the four listed 1,024-path checkpoints these SHA-256 digests are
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
[native validation](gross-offset-portfolio-stress.md) is recorded separately.
One independent second-wave metadata-repair replay on `6468241` reported a
different raw-mark digest (prefix `08a2f2a6`), while its stored marks, profiles,
source identities, net XVA and independently compared native XVA CSV were
identical. The cause and magnitude of that raw-only difference were not measured;
the third-wave benchmark recovered the baseline raw digest.

The original local machine receipts (`baseline1024.json`, `compact1024.json`,
`wave2-1024.json`, `wave3-1024.json`, and paired 128-path receipts) contain phase call counts, all
source hashes, raw/stored/profile digests, exact XVA and RSS bytes. For a new
measurement, use the same source case and record the exact checkout/hash;
recompute outputs independently and compare them before reporting elapsed time.
The historical summaries are recorded here for readers; they are not consumed
by runtime calculations.

## Fresh native ORE comparison and path scaling

The independent native executable was ORE 1.8.15.0 (arm64 RelWithDebInfo,
QuantLib 1.41; executable SHA-256
`4a41fe08895fed4868107e225119b29e47e6af86c71512071d363ca6d84e53c4`).
The INGOT interpreter was Python 3.12.13, QuantLib 1.44, NumPy 2.5.5.
These are sequential, single-process measurements on the same machine.
Each pair used isolated raw-only copies; input hashes were checked before
and after. All calculations use the same 84 trades, 242 future monthly
observations plus t0, and the original seeded Sobol Brownian bridge.

| Paths | Native ORE elapsed / RSS | INGOT elapsed / RSS | Scope and result |
| ---: | ---: | ---: | --- |
| 128 | 19.272 s / 1.512 GiB | 15.309 s / 0.577 GiB (`6468241`) | Both complete CLI runs with original flags and cube exports. 89 XVA rows byte-identical. |
| 1,024 | 128.306 s / 0.203 GiB | 13.755 s / 1.476 GiB (`6468241`) | Lean native CLI vs INGOT core; 89 XVA rows byte-identical. |
| 2,048 | 249.970 s / 0.329 GiB | 12.403 s / 2.557 GiB (`806111e`) | Lean native CLI vs INGOT core; 89 XVA rows byte-identical. |

Only the 128-path row has matched original CLI report controls. Native ORE
writes some additional auxiliary calibration and market-data files and its
compressed cube bytes differ, so even this row is not byte-equivalent
output transport. Its 84 NPV and 2,210 flow row identities match; maximum
absolute base-currency NPV discrepancy is about €0.000002 and cashflow PV
discrepancy less than €0.000001. Native/INGOT raw and net cube CSVs differ in
bytes; strict pathwise parity is not claimed.

The 1,024 and 2,048 native runs omit the simulation cube/aggregation
serialization filenames and raw/net cube output filenames. Both EXPOSURE
and XVA remain active, using the in-memory native cube. Native still
computes NPV, cashflows, exposure and XVA and writes about 7.27 MB of
reports; the native XVA analytic took 127.63 s and 249.25 s, respectively.
INGOT's core measurement does not serialize cubes or full CLI reports.
XVA CSV rendering took about 0.33 s after each core stopwatch and matched
all 89 native rows, including individual trades. **The roughly 20× contrast
at 2,048 paths is not an equal-output CLI speedup.** The memory figures also have different semantics: native lean suppresses
cube publication and native cube storage differs from INGOT's retained dense
float64 core arrays.

The directly comparable third-wave INGOT core runs at exact `806111e`
were 11.335 s for 1,024 paths (20,901,888 marks) and 12.403 s for 2,048 paths
(41,803,776 marks): 9.4% more time with twice the paths; RSS grew from 1.423
to 2.557 GiB. In the 2,048-path native/INGOT comparison, each netting set's
CVA matched to the printed cent (€17,630.94, €15,205.83, €24,984.41,
€18,604.40 and zero). DVA was not requested by this CVA-only source.

The 2,048-path input differs from the original 1,024-path case only in
`<Samples>2048</Samples>` (simulation file digest
`7c82f65d236d95f8300225deda2bdb8c3124ae37fa47bda8b2b92e8747c8f448`);
the only difference between the two engines' 2,048-path inputs is the
native lean output configuration. All source changes were recorded; no
saved ORE outputs were supplied to INGOT.

## Streaming the large CLI reports

Dense computation is only one memory cost. The depth-one CCS and linear
source routes now stream raw/net CSV rows and compressed sparse simulation
cubes into the existing transactional report staging area. The publication
contract owns the actual staged byte count and SHA-256 rather than a
pre-materialized report string. Other routes (e.g. exercise and MPOR) and the
aggregation-scenario buffer remain unchanged.

For the same original 84-swap, 128-path full CLI source, the separate paired
INGOT benchmark was:

| Exact checkpoint | Full CLI elapsed | Peak RSS |
| --- | ---: | ---: |
| `806111e`, buffered report payloads | 13.655 s | 608.94 MiB |
| `66b3d2c`, streamed depth-one reports | 13.176 s | 323.00 MiB |

Both exited zero with the same source hashes. All **109 files** (including
log and generation manifest) were byte-identical, totaling 149,976,771 bytes;
all 107 computed reports retained the same publication manifest digests.
Streaming reduced observed peak RSS by 47%, without changing report schema,
format, ordering or compression. The marginal 3.5% time improvement is one
measurement, not a statistically established performance difference.
Key file digests match across both runs:

| File | SHA-256 |
| --- | --- |
| `rawcube.csv` | `a7a12dbf4064066e4d44938c740f38c71e4a68e5ba1ae22ccd0855898258f8e1` |
| `netcube.csv` | `ff6754db7d102ee355120817d5019ee76a43474922ae9aa6065b2a7bede88d12` |
| `cube.csv.gz` | `a473bfebb9ede4ab92a97711f609d0322d9df83498aa4818a2d9697c0fd22b7c` |
| `ingot_original_report_manifest.json` | `040de1a661886c194e516f610bd59353f62726e977c226fdbea08efc2b5b01a2` |

A separate actual linear FRA + USD OIS source test produced all 17 identical
files totaling 1,283,011 bytes, including the manifest; elapsed time changed
5.388 → 5.349 s, peak RSS 106.73 → 105.44 MiB. This is a transport-only
change, not a reduction in simulated paths, reporting coverage or numerical
precision. Higher-path streaming report timings have not yet been measured;
the 2,048 core peak RSS above still includes the dense valuation cubes.

## Bounded swap pricing and native precision storage

The CCS/IRS source path retains the original full configured Sobol simulation
and prices exact contiguous slices of its path population, rather than
restarting the stream or changing its path count. A slice includes all event
dates and carries the parent model/source lineage and its own exact path IDs.
The adaptive default caps each raw pricing slab at 2,048 paths and approximately
320 MiB (one path minimum); `build_original_exposure_ccs_xva(...,
path_batch_size=...)` may explicitly override the slab size. Path-independent
moving-curve recipe geometry is shared sequentially, not path-dependent bonds
or vectors. The final raw cube remains double precision; raw mark portfolio
views reuse its immutable bytes. The deflated native stored cube rounds once
at the existing float32 boundary and now retains that actual storage precision.

The global exposures, PFE and CVA/DVA calculations still consume the complete
ordered parent cube. In particular, the global nearest-rank PFE is not a
mean of per-batch quantiles. The public result still materializes both cubes
and the full source simulation; this is a bounded pricing workspace, not a
fully out-of-core valuation engine. Separate early-exercise regression routes
have not been batched.

Controlled core measurements on the same 84-swap, 243-date stress book:

| Paths | Core elapsed | Peak RSS | Native stored cube |
| ---: | ---: | ---: | ---: |
| 2,048, previous `806111e` | 12.403 s | 2.557 GiB | 318.94 MiB (widened) |
| 2,048, compact default | 13.104 s | 1.322 GiB | 159.47 MiB |
| 8,192, four 2,048-path slices | 38.159 s | 3.993 GiB | 0.623 GiB |

The 2,048-path compact run lowers observed peak RSS by 48%, with about a
6% measured time increase. Its source hashes and all 89 native-compatible XVA
CSV rows match the fresh 2,048-path comparison above. A separate same-parent
2,048-path A/B (one full pricing population vs two 1,024-path slices) had zero
numerically differing raw or stored marks (41,803,776 coordinates each) and
identical global net exposure profiles. Independent-process floating point
hashes are not asserted identical where simulator alignment/rounding differs.
Both the default compact and forced two-slab runs had identical normalized
raw/stored/profile hashes in their fresh measurements.

An additional raw-source variant of the stress book with 128 paths, four
active cash CSAs in EUR/USD/GBP and a fifth inactive legal net (explicit
simulation/aggregation remuneration index coverage) confirmed that 63/63/2
path slices versus the complete same-parent population preserve raw/stored
bits, all trade and net exposure profiles, pathwise settled collateral and
exposure ledgers, and CVA exactly. This is an internal equivalence check,
not a fresh native comparison of the altered CSA inputs. The 8,192-path core
run changes only the configured sample count from the 2,048-path unsecured
case, creates no large report dumps, and makes no native parity or full CLI
throughput claim.

## Other evidence and boundaries

- Deterministic pricing already benefits from using QuantLib in coherent
  contexts. A single-trade comparison is not a representative end-to-end
  XVA performance measurement. See [Example 51](cli-compatibility.md).
- [PythonORE microbenchmarks](fast-validation.md#analytic-checks-and-performance)
  measure matched 1F LGM numerics and conditional bond queries, not arbitrary
  products, native C++ ORE or file-based XVA.
- [Stress validation](gross-offset-portfolio-stress.md) includes earlier
  concurrent and unmatched runs; the separate fresh CLI measurements above
  provide the controlled, bounded comparison.
- The [unit suite](parallel-unit-tests.md) uses isolated processes to avoid
  global QuantLib state interference. A faster unit-test suite is not a
  faster valuation engine.
- PyTorch/AAD, full 128-trade mixed CSA/exercise integration, general
  out-of-core cube storage, and production throughput are not established
  by these timings. Do not average chunk quantiles or weaken economic tolerances.
