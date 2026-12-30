# Bounded source-calibrated ActualDate paired XVA population

This is a narrowly admitted large-grid route, not a general ORE compatibility
claim. The existing materialized paired producer and its 1,000,000 union-mark
cell guard remain in place for ordinary smaller runs and all other books.
When a source exceeds either that guard or the independent 1,000,000
default-aggregation-cell guard, the forward route admits only an ActualDate
NoLag plain swap portfolio (CCS plus optional term IRS), one active legal net,
same-EUR cash CSA with EUR-EONIA remuneration, daily call/post, two-week
lag, zero thresholds/MTA/fixed IA/spreads, monthly 1M grid and the proven exact
SobolBrownianBridge/Steps/JoeKuoD7 ISDA process; at most 242 valuation dates, 484 union
future dates, 2,048 paths, three trades, five aggregation keys and five model
currencies. It uses a fixed 256-path slab; unsupported controls, mixed option
books, multiple/inactive netting sets and StickyDate are not widened. Explicit
internal smaller slab sizes are useful for exactness tests. The existing
publisher remains atomic and no simulation approximation or replacement
random sequence is introduced.

## What is retained

- Calibrate the selected source model once. Compute its complete ordered path
  identity, model/curve fingerprint and source hashes before generating slabs.
  One Sobol cursor owns the original global point order; each slab uses the
  transition's original global BLAS column shape, retaining only its own
  states. This avoids path-width-dependent floating arithmetic changes.
- Resolve the matching conditional pricing market for each child, price all
  original union fixing dates, and retain only the native-rounded default PV
  and raw closeout depths plus signed flow depths if selected. Validate global
  time-zero path independence before narrowing at the original float32
  boundary. Signed positive/negative flows remain distinct.
- Bind the original default-date aggregation keys from each child into one
  immutable C-order [date, path, key] float64 owner. The metadata-only parent
  identity checks exact contiguous IDs and source/grid/model identity across
  all children. Report emission needs no full union path or market object.
- Reuse existing global collateral/XVA and exposure calculations on the
  completed compact default rows. PFE and EPE are over the **full** path
  population, never an average of slab-level statistics. Native report row
  ordering, flow signs and rounding are unchanged.

At the admitted maximum, retained default and raw closeout depths contain
2 × 3 × 243 × 2,048 float32 values (~12 MB), signed flows if selected add
another ~12 MB, and five aggregation keys add ~20 MB. Actual process RSS also
includes pricing scratch, calibration, immutable copies, collateral and report
construction: these are not total process memory estimates. Pricing can be
slower than materializing a smaller population; the ordinary 75-date route
therefore remains unchanged.

Saved replay keeps the general structural reader cap of five million cells
and generic 32 MiB wire digest limit. Only after validating the same bounded
source policy can the reader accept an exact native paired float32 shape
(up to 3 × 242 × 2,048 × 4) and 96 MiB wire size. The generic structural inspection API remains capped; this is a source-bound
saved replay admission only. The extension is needed
because native ORE can write uncompressed text under a `.gz` filename. Exact
headers are checked before allocation, and source keys and dates must match.
The same scoped limit applies to both file digest passes; decompressed-byte
and aggregation reader caps are unchanged. No extra size admission for other
books or sources.

## Independent acceptance (30 December 2026, Apple Silicon)

Real calibrated three-trade source, pinned native ORE source revision
`bf423b2bfe863914618ff8062a28c58038a0d0ab`. Full-grid signed witness uses the
existing `WePay` paired fixture (shortened principal coupon/reset payment
window), source seed 137, 242 monthly observations, 485 union dates including
as-of, 2,048 scenarios, nine model factors and five default aggregation keys.
The one-trade subset retains only the genuine Funding-NonReset trade and
exercises the independent aggregation guard: 991,232 union-mark cells, but
2,478,080 default aggregation cells. Native signed depths 2 and 3 each
contained 2,048 nonzero values; the earlier
monthly BothPay/WePay benchmark had no signed payment in its windows and is
not counted as a nonzero-flow witness.

| Run | Elapsed s | Peak RSS MB (decimal) | Result |
|---|---:|---:|---|
| 75 dates × 2,048, legacy | 8.500 | 439.4 | Ordinary full path producer |
| 75 dates × 2,048, forward 256 | 11.400 | 223.9 | All 12 report/cube bytes identical |
| 242 dates × 2,048, direct legacy reference | 15.164 | 741.8 | Test-only call to existing full-width helpers, no production guard change |
| 242 dates × 2,048, explicit forward 256 | 23.999 | 505.0 | All 12 files byte-identical to full-width reference |
| 242 dates × 2,048, ordinary auto route | 24.999 | 452.7 | All 12 files byte-identical to reference |
| 242 dates × 2,048, fresh native ORE | 86.287 | 3,461.9 | Native producer, 86.02s internal run |
| Generated cube saved replay | 15.796 | 321.6 | All 11 retained XVA/transport files identical |
| Native plain-text cube saved replay | 15.992 | 324.0 | All 11 retained XVA/transport files identical to native |
| 242 × 2,048, one-trade compact (aggregation-only guard) | 19.351 | 402.7 | All ten files identical to direct full-width reference |
| 242 × 2,048, one-trade full reference | 11.544 | 667.7 | Test-only legacy helper |
| 242 × 2,048, one-trade fresh native ORE | 67.128 | 1,066.8 | Every depth cell and all eight financial reports exact |

Times are individual cold process measurements, not a universal performance
claim. The direct legacy reference is deliberately outside its old producer
admission; used only as an isolated numerical control. The genuine large
ordinary route reduces peak process RSS ~39% versus this reference, with a
runtime trade-off. Native ORE emits additional supplemental outputs, so the
comparison is not an equivalent-workload speed guarantee. The generated and
native saved replay retain the existing explicit *incomplete requested
artifacts* exit state for supplemental reports; all supported XVA files are
published. Inactive NPV is not reproduced by saved replay. Reconfiguring the
successful ordinary output to 2,049 paths refused before publication and all
12 financial/transport hashes remained unchanged.

### Exactness and native differences

The streamed producer and direct full-width Ingot reference were **byte
identical on all 12 requested CSV/gzip artifacts**, including every native
float32 depth, every signed flow, aggregation, exposure and XVA report.
No native ORE mismatches were introduced by path batching. Native ORE versus
Ingot values on this large source were compared across every cell:

| Native depth | Compared cells | Differences | Max abs |
|---|---:|---:|---:|
| Stored default PV | 1,486,848 | 107 | 0.0625 |
| Raw closeout PV | 1,486,848 | 121 | 0.0625 |
| Positive signed flow | 1,486,848 | 0 | 0 |
| Negative signed flow | 1,486,848 | 0 | 0 |
| Time zero | 3 | 0 | 0 |

Relative error versus `max(1, abs(native))` was at most 6.30e-7 and 8.83e-7
for default and closeout PV respectively. Default aggregation values (495,616
cells per key) had absolute errors at most 1.60e-12 for EUR-EONIA, 1.56e-12
for EUR-EURIBOR-3M, 7.91e-14 for USD-LIBOR-3M, 6.14e-11 for USD FX and
3.48e-10 for the numeraire. These are measured differences, not a newly
relaxed acceptance tolerance. Native NPV, XVA, all trade profiles, netting
exposure profile and sensitivity report were byte-identical. COLVA had three
numeric entries differing by 0.0001. Comparing report records by native
trade/path/date/depth coordinates, rawcube had 161 differing numeric values
(max 0.0625) and netcube 125 (max 0.0625). No keys or rows were dropped.
Native saved replay was exact including the raw/net CSVs, preserving their
native trade ordering. Generated cube saved replay retained exact bytes.

Reference generated artifact SHA-256 (ordinary and forward/direct legacy
controls identical):

- `npv.csv`: `93dc20a8828df28c9529ef5cf3998d1f64cfbb7e533a36cfd08a5e888953b97d`
- `xva.csv`: `c25bf092cfbae01bf92a10643ead4460a3d160a56e34a3fc0898a44bcfadc4d7`
- `cube.csv.gz`: `f9cbf4a5bbc1b5fb0a0064266fd3f7ac6de60a795c01598c2f77cbc25e104758`
- `scenariodata.csv.gz`: `af079e00f4d21b7b05350a67317fd224c14646044466867dbf7b5ff00679bfc5`

Portable tests cover exact global fingerprint and uneven last-slab arithmetic,
shape/legal-net/currency/product/option/control guards, the narrowly scoped reader and
wire limits. The optional real-source integration requires the existing
`INGOT_CCS_NOLAG_FLOWS_ORACLE` fixture root and checks the signed forward
population against the legacy producer. Setting `INGOT_RUN_FULL_GRID_PAIRED=1`
also runs the expensive one-trade ordinary CLI and rejects an oversized
source without changing previous financial output. Native full-grid acceptance is an
explicit local evidence run, not implied by portable CI alone.

## Follow-up performance pass (same signed 242×2,048 source)

The 256-path cap and admission policy remain unchanged. Reuse detached
path-independent moving-curve geometry and source curve bindings across
slabs, construct ActualDate fixing dates in the initial conditional market
rather than running the same validation twice, and retain independent
path-dependent caches in each child. For the paired raw CSV, convert bounded
path blocks to Python floats and group the two/four output depths per path;
for the sparse wire cube, select and convert only nonzero path rows before
formatting. Native tie/negative-zero semantics and gzip bytes are unchanged.
The global BLAS column width is deliberately retained: smaller GEMM shapes
were previously shown to alter state bits. Padding is already reused within
each slab and is not widened to a full union path cube.

Instrumented stage observations (same actual source, all 12 hashes exact):

| Phase | Baseline s | Candidate 256 s |
|---|---:|---:|
| Calibrated slab production (incl. calibration) | 8.48 | 5.77 |
| Mark pricing | 2.27 | 1.88 |
| Signed flow build | 0.36 | 0.35 |
| Aggregation binding | 1.45 | 0.86 |
| Total compact population build | 12.68 | 9.01 |
| Report serialization, excluding publication overhead | 5.80 | 3.49 |
| Full instrumented process | 22.93 | 17.27 |

Stage measurements are not additive when nested. Instrumentation observes all
364 MB of output; memory is process peak RSS, not a scratch-only estimate.

| Experimental width | Elapsed s | Peak RSS MB | Byte parity |
|---|---:|---:|---|
| Baseline 256 | 22.93 | 516.3 | 12/12 |
| Optimized 256 | 17.27 | 481.2 | 12/12 |
| Optimized 384 (experiment only) | 16.04 | 560.7 | 12/12 |
| Optimized 512 (experiment only) | 14.77 | 590.0 | 12/12 |

The 384/512 experiments are **not** production admission. The 256-path
configuration keeps the prior cap and avoids paying the observed extra
80–109 MB merely for another 1.2–2.5 seconds. These are instrumented single
observations; repeatability is assessed below using alternating ordinary
installed-wheel processes, not only the best sample.

### Uninstrumented alternating ordinary runs

Two baseline/candidate pairs, separate fresh processes and fresh copies of
identical source input, same thread settings, exact 12 output hashes at every
run. The baseline is the preceding ordinary 256-path producer plus the
source-admission correction; the candidate retains the exact same 256-path
shape.

| Run | Elapsed s | Peak child RSS MB |
|---|---:|---:|
| A1 baseline | 24.276 | 467.7 |
| B1 optimized | 18.426 | 446.8 |
| A2 baseline | 24.745 | 457.8 |
| B2 optimized | 18.322 | 462.5 |
| Median runtime | 24.511 → 18.374 | 25.0% lower |

An additional ordinary final-wheel run after the static-volatility admission
check produced all 12 exact hashes in 18.453 s, peak 451.4 MB. It is not
included in the paired median.

Peak RSS ranges overlap; observed means/maxima are slightly lower, not a
claim of uniform memory reduction. The optimized 256 cap retains the major
memory saving against the direct full-width reference (~742 MB). Native
saved replay after the formatting and geometry changes took 13.870 s and
322.7 MB peak RSS and reproduced all 11 native saved reports and cube files
byte-for-byte. The final wheel with the tightened market-volatility guard
independently reproduced all 11 files in 13.105 s / 319.3 MB. Its
pre-existing supplemental-artifact incomplete status
remains explicit. Independently, widened saved admission now rejects
uncorrelated trailing factor families, non-Simple scenario, out-of-range
native seed and stochastic FX/optionlet volatility before cube hashing or
reading; these guards match the producer rather than allowing a low-level
IR/FX parser to ignore extra source controls.
