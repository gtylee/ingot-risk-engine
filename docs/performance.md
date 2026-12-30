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

## Matched lean CLI benchmark (9 December 2026)

A fresh sequential native-vs-INGOT scale ladder, using the same raw inputs
and the same lean XML in both engines. INGOT source tree
`26216b079fe84c31c9b8d6dd90e314c32e112434` (remote main `3e5c06b`) was
benchmarked from the byte-identical local candidate `da0dde1`. ORE
1.8.15.0 arm64 RelWithDebInfo, QuantLib 1.41, executable SHA-256
`4a41fe08895fed4868107e225119b29e47e6af86c71512071d363ca6d84e53c4`;
raw ORE source revision `bf423b2bfe863914618ff8062a28c58038a0d0ab`.
INGOT Python 3.13.3, QuantLib 1.44, NumPy 2.1.1; same Mac Studio arm64,
macOS 26.5. BLAS/OMP/MKL/vecLib/NumExpr thread environment set to one,
one process per observation. This is not a multi-thread tuning comparison.

Each engine ran its ordinary CLI on a separate isolated copy, timed from
process invocation to exit including financial report serialization:
`ore Input/ore.xml` versus `python -m ingot Input/ore.xml`. All six
executions exited zero, and source-file hashes matched between engines
and before/after each run. The book has 60 IRS and 24 CCS, EUR/USD/GBP/CHF/JPY,
five inactive EUR-collateral zero-MPOR agreements, 242 future monthly
observations plus t0, seed 1937 and Sobol Brownian bridge. See
[the gross-offset fixture](gross-offset-portfolio-stress.md) and the raw
source generator `tests/integration/novel_multicurrency/gross_offset_cases.py`:
`stage_stress(source, root, samples=N, seed=1937, subset="swaps",
active_csa=False, grid="242,1M", large_reports=False)`.
The lean configuration disables cashflow and additional-result reports,
omits simulation/aggregation cube filenames and raw/net cube output
filenames; keeps NPV, simulation, exposure by trade and netting set, and
CVA active. No native output is consumed by INGOT.

| Paths | ORE seconds | INGOT seconds | Ratio | ORE report bytes | INGOT report bytes | XVA CSV SHA-256 (both) |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 128 | 16.131 | 9.085 | 1.78× | 6,599,962 | 1,686,789 | `82771ac99bee250b6e7e1f1ee13846a3e4f14e344c304b8cfc249103c5e92b3a` |
| 1,024 | 120.142 | 10.465 | 11.48× | 6,602,068 | 1,688,159 | `5b80cc0638fd0af443306b7e24948efe86c049b80a687c53ad0053a25db85a0a` |
| 2,048 | 252.588 | 13.397 | 18.85× | 6,602,570 | 1,688,139 | `f7cff36f5cf82a807692a8125365f9f8dcb64d88cee91b883ec684986afe357a` |

Every pair has exactly 89 byte-identical XVA report rows. DVA was not
requested. The same lean financial scope does not mean identical output
transport: ORE emits extra auxiliary reports. No claim of strict native
pathwise cube equality, universal product support or statistical timing
significance follows from these single process runs.

Common entry XML SHA-256:
`41e623ff00bfb797cd3898732fd7d09bf2fb7f3542c697bb27899f2963ae5f5e`.
Common portfolio SHA-256:
`b9f2e0f3d1b5f04da06f9b9088cb5b5f3dea6e394b32de434291d77bf4d3d80d`.
The simulation file hashes by path count are:
- 128: `32a3debe83711abdf400995501ff47c1db67a2e35b450f391fa8b13ce500f059`
- 1,024: `d8dae6da4a488fc4f28bdb21b7b71422410f55fbef6e9ceed3d221bf714bca4f`
- 2,048: `7c82f65d236d95f8300225deda2bdb8c3124ae37fa47bda8b2b92e8747c8f448`

### Illustrative native ORE size extrapolation

Using the measured 252.588s native CLI at 84 trades and 2,048 paths as
the anchor, a proportional model gives the following **unmeasured**
illustrations with the same 243 dates and output scope:

| Trades | Paths | Assumed scaling | Projected native ORE wall time |
| ---: | ---: | --- | ---: |
| 84 | 4,096 | 2× paths | 505 s (8.4 min) |
| 84 | 8,192 | 4× paths | 1,010 s (16.8 min) |
| 1,000 | 2,048 | 1,000/84× similarly structured trades | 3,007 s (50.1 min) |

These projections assume constant marginal work and unchanged process and
output configuration; initialization costs, valuation complexity, netting,
cache reuse, memory pressure and native parallelism can change actual
scaling. The separate synthetic INGOT AAD and compressed books have
different economics and outputs; no native speed ratio is inferred from
their timings.

### Illustrative full-rerun versus AAD extrapolation

For a central-bump calculation with a base plus two independent full CLI
runs per factor, the hypothetical total is `(1 + 2F) × forward time`.
Using the observed 2,048-path times:

| Factor count | Independent full runs | ORE naive serial time | INGOT naive serial time |
| ---: | ---: | ---: | ---: |
| 22 | 45 | 3.16 h | 10.05 min |
| 100 | 201 | 14.10 h | 44.88 min |

Actual sensitivity implementations can reuse affected dependencies,
parallelize, or have different risk scope, so these are not measured
sensitivity engine times. Separately, the [frozen-model AAD benchmark](aad-multicurrency-performance.md)
measured 100 synthetic IRS/FX forwards, 1,024 paths, 58 dates:
80.793s for 22 independently bumped market axes versus 1.112s for AAD,
with NPV/CVA/DVA sensitivities reconciled. A 1,000-trade, five-currency,
2,048-path, 243-date synthetic book took 11.276s forward and 35.346s for
all 66 gradients including setup, a 3.1346× multiplier. Applying that
multiplier to the 84-swap CLI time gives an illustrative 42.0s at 22 axes
**if** an equivalent supported AAD scope and cost ratio were achievable.
This is not an observed runtime, does not assert AAD support for the mixed
CCS XML portfolio, and does not extrapolate AAD cost to 100 factors.
Native ORE itself implements computation-graph AAD and has a prototype
CVA sensitivity example at the pinned source revision
(`Examples/Performance/run_cvasensi.py` and `ore_cvasensi.ipynb`). Its AAD
route was **not** timed here. Do not compare this hypothetical figure
directly against actual ORE risk or AAD performance.

## Streaming the large CLI reports

Dense computation is only one memory cost. The first depth-one CCS and linear
source routes streamed raw/net CSV rows and compressed sparse simulation
cubes into the existing transactional report staging area. The publication
contract owns the actual staged byte count and SHA-256 rather than a
pre-materialized report string. At that checkpoint the other routes (e.g.
exercise and MPOR) and the aggregation-scenario buffer remained unchanged.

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
precision; the 2,048 core peak RSS above still includes the dense valuation
cubes.

### Full 84-swap × 2,048-path CLI serialization (9 December 2026)

A subsequent optimization removes repeated CSV quoting, scalar array indexing
and sparse zero scans. It prequotes the original text-field dialect once per
trade/net, preserves the exact fixed/scientific float formatting, and scans
nonzero sparse marks in original coordinate order. The aggregation-scenario
report now captures immutable float64 matrices and streams gzip bytes at the
existing depth-one publication boundary. Its eager API still uses one-shot
gzip for caller-selected compression levels (including zero). Other eager
product-report routes have not been converted to deferred publication.

The matched full CLI run used the same raw-only 84-trade, five-currency book
(60 local swaps and 24 CCS, 2,048 paths, 243 dates including t0), default NumPy
backend, the same source files and Python 3.13/NumPy 2.1.1/QuantLib 1.44, one
CPU thread for numeric kernels. Both ran `python -m ingot Input/ore.xml` in
the same scratch case with all NPV, cashflow, simulation and XVA outputs
requested. The stopwatch includes startup, valuation, report rendering,
compression and transactional publication; receipt hashing was outside it.

| Exact checkpoint | Full CLI elapsed | Peak RSS |
| --- | ---: | ---: |
| `0e6a847`, previous report transport | 70.686 s | 1.759 GiB |
| `bf95a3f`, batched rows and scenario streaming | **35.099 s** | **1.356 GiB** |

The baseline's separate first measurement was 70.41 s and produced the
same bytes. The paired run is a **2.01×** end-to-end speedup and **22.9%**
lower peak RSS (child-process resource measurement). Every one of the
**109 files**, including the log and manifest, had identical SHA-256 and
size: **2,425,042,232 bytes** total. All 13 raw source-file hashes matched
before and after each run; no expected/oracle outputs were read. Both
CLI exits were zero and both manifests complete. This is one controlled
pair on the Mac Studio, not a native ORE speed ratio or a statistical
speed guarantee. The two report sets were hashed in sequence and removed
rather than retaining duplicate gigabytes of CSVs.

| Output file | SHA-256 (both revisions) |
| --- | --- |
| `rawcube.csv` | `69e8ba0f67636636a76fac409e6aa99dd5127550b532312009ad59152ecdbcdc` |
| `netcube.csv` | `580c060d06c4586a873c26e30a9657adf945ff12d4d45dcdacb186e6ea6fac17` |
| `cube.csv.gz` | `baeacfeaacef2cfa2bc3ffeeabee070105a2c3f9293461ae9060f17c11a85ed2` |
| `scenariodata.csv.gz` | `6730cfb76a9efddd288235f448912bf6c62a092b3deca96b7ae04ac377860b0e` |
| `ingot_original_report_manifest.json` | `e63329b0bcb6a09e4cf4feb8a6b5ef0dc3dda05d4af5592287ee63a778b6a316` |
| `xva.csv` | `f7cff36f5cf82a807692a8125365f9f8dcb64d88cee91b883ec684986afe357a` |

The raw portfolio and simulation digests were
`b9f2e0f3d1b5f04da06f9b9088cb5b5f3dea6e394b32de434291d77bf4d3d80d`
and `7c82f65d236d95f8300225deda2bdb8c3124ae37fa47bda8b2b92e8747c8f448`.
Focused report regressions also check CSV escaping for quotes, commas,
newlines and Unicode, exact signed zero/edge float formatting, odd path
blocks, repeatable immutable snapshots, and exact gzip headers and payloads.


### Same calculation, lean output configuration

The bounded source CCS-containing swap route also honours native ORE's
optional report transport. For one combined exposure/XVA run, retain the
active `npv`, `simulation` and `xva` analytics, `cva=Y`,
`exposureProfiles=Y` and `exposureProfilesByTrade=Y`. Select only the summary
outputs with these changes in `ore.xml`:

- `npv/additionalResults=N`, `cashflow/active=N`;
- omit or empty `simulation/cubeFile` and
  `simulation/aggregationScenarioDataFileName`;
- omit or empty `xva/cubeFile`, `xva/scenarioFile`,
  `xva/rawCubeOutputFile` and `xva/netCubeOutputFile`.

The in-memory path calculation, netting, native float32 mark storage, all
path ranks and CVA are unchanged. In ORE C++ `oreapp.cpp` enables
`writeCube` for a nonempty `simulation/cubeFile`; `XvaAnalytic` returns both
simulation cube and scenario data under that switch. The aggregation name
alone is not an independent write switch. If the cube is requested and the
aggregation name omitted, ORE uses `scenariodata.csv.gz`. The raw and net
CSV selectors are independent. A supplied XVA file reference must still
match the selected simulation output in this bounded adapter; XVA-only
file loading is not implemented by this route. The manifest explicitly
records omitted reports as `NOT_REQUESTED` and confirms in-memory simulation
completed. No unrequested large transport is prepared or serialized.

On the identical 84-trade, five-currency, 2,048-path, 243-date source, the
lean configuration at exact `5c335cd` produced:

| Workload | Wall time | Peak RSS | Output bytes |
| --- | ---: | ---: | ---: |
| Optimized full publication (`bf95a3f`) | 35.099 s | 1.356 GiB | 2,425,042,232 |
| Lean source output (`5c335cd`) | **14.325 s** | **1.342 GiB** | **1,688,122** |

A separate lean run at `6a73ccb` took 13.905 s and produced exactly the same
103 file hashes, including its manifest, as the corrected `5c335cd` run.
Only the `ore.xml` report controls differed from the full source; all 12 other
raw input hashes were unchanged. All 101 retained financial files were
byte-identical to the full output: NPV, XVA, all 84 trade and five netting-set
exposure profiles (including global EPE/ENE/PFE), and ten small native inactive
CSA side reports. ORE's individual exposure publication includes those side
reports; they are not large scenario dumps. Both CLI runs exited zero and
both manifests were complete. The output count also includes log/manifest.
The lean runtime is a different **output workload**, not an equal-output
valuation speedup; it retains the same calibrated paths and global profiles.

After integrating the exact binary32 exposure aggregation optimization (and
separate opt-in compressed portfolio API), the same ordinary uncompressed
lean source at `b511c9d` took **12.968 s** and **1.330 GiB** peak RSS. All
103 output file hashes, including log/manifest, were identical to `5c335cd`;
all raw source hashes were unchanged. This measures the existing source CLI,
not the separate net-only compression mode.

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

## Observation-exercise cube publication

The public `python -m ingot Input/ore_swaption.xml` route now streams the
exercise report cubes through the existing transactional publisher. The
direct report renderer retains its eager default. On the Mac, separately built
and installed baseline and candidate wheels were run in fresh alternating
processes against the same 2,048-path scratch fixture, with Python 3.12.13,
NumPy 2.5.5 and QuantLib 1.44:

| Run | Wheel | Elapsed | Peak child RSS |
| ---: | --- | ---: | ---: |
| 1 | baseline `73cb78a7` | 33.2240 s | 926.33 MiB |
| 2 | candidate `9190c3e6` | 33.3260 s | 604.80 MiB |
| 3 | baseline `73cb78a7` | 33.7146 s | 916.69 MiB |
| 4 | candidate `9190c3e6` | 33.8239 s | 577.16 MiB |

The candidate median peak RSS is **35.9% lower** (590.98 vs 921.51 MiB); median
elapsed time is **0.32% higher**, within the 5% limit. All 35 published files,
including the manifest and log, were byte-identical in both pairs and across
repeat runs (164,535,372 bytes). Both wheels returned status 255 because the
overall ORE request remains partial; the observation-exercise artifact itself
was complete in both runs, with 13 trades, 82 observations and both netting
sets complete. `rawcube.csv` had 2,156,557 data rows (122,644,886 bytes; SHA-256
`9fa215662d19f96103031f3a92671e4b3c48ca47d77c9c66aec3e10ba0d9f342`);
`netcube.csv` had 331,778 rows (12,813,633 bytes; SHA-256
`5b2c290e8159d8daf773faa2eb562f413dfbc7b0610be8c044b7119eec4a4720`).

This fixture came from native Engine commit `bf423b2bfe863914618ff8062a28c58038a0d0ab`.
The unchanged `ore_swaption.xml` has SHA-256
`32b42ea8f6b9ac8cdb3be6aa83132f55912f9d975dd91c89561b178227787ad4`; its
staged benchmark copy removed the effective CHF `calendarAdjustment` reference
and set simulation `Samples` to 2,048. Both wheels used that same adjusted
copy. The unmodified entrypoint stops at the CHF calendar preflight, so these
measurements do not establish behavior or performance for the original XML.
The local baseline is the same-tree mirror titled “Mirror upstream main
through #77 (02e3b7e0)”; no claim is made that the upstream Git object was
available locally. The native ORE executable was not run.

## Late-December scoped performance

The credit source and paired transport improvements address different costs;
none should be multiplied together into a full-engine speed claim.

- [Selected credit quote indexing](selected-credit-index.md): 1/10/100 synthetic
  distinct credit references, 3.734/36.966/396.325 ms to
  2.390/4.521/28.905 ms median on the identical local fixture (1.56×/8.18×/13.71×).
  One quote scan; matching financial/provenance digests. This isolates the
  credit-source phase, not complete XVA.
- [Forward Sobol cursor](simulation-kernels.md#forward-source-sobol-cursor):
  exact double-precision draws at 127/257 window widths; isolated sequence
  transport 1.24×/1.09×. The public source simulation remains full-width.
- [Paired mark-depth sink](paired-depth-sink.md): removes retained full-union
  result cubes for supported ActualDate swap books. The 75-default-date,
  2,048-path case retained identical report bytes. Single-run wall times
  (report on/off) 10.245/8.688 s baseline and 10.993/8.178 s candidate; no
  comparable old worker RSS measurement. Neither a durable timing improvement
  nor a measured peak-RSS reduction is asserted. StickyDate and paired mixed
  options use their separately verified existing full-mark producer.

The separate exact-path slab proof uses 151 union points (75 monthly default
observations, their closeouts and as-of), 9 factors and 2,048 paths; slab widths
127, 256 and 257 preserve factor and derived coordinates in the proof. The
256/257 public-source comparison preserves all 12 financial/transport files.
Traced sequence/derived-state workspace fell from about 67.18 MB to 4.82–9.23 MB
while measured computation became slower (4.01–4.14 s to 5.04–6.39 s). These
are proof-level traced bytes, not process RSS. This is not a replacement of
full-width generation or permission to exceed supported grids. Both paired
union-mark and aggregation-cell limits remain one million; the full 242
monthly default-date × 2,048-path three-trade case is refused.
