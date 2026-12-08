# Mixed near-offset gross exposure stress

This is a new **validation fixture**, not a claimed INGOT capability or a
runtime oracle. It constructs 128 trades on committed raw ORE inputs at
`bf423b2bfe863914618ff8062a28c58038a0d0ab` with no output files copied.

The mixed portfolio contains 60 fixed/Ibor IRS, 24 CCS (EUR/USD, EUR/GBP,
EUR/CHF, EUR/JPY, including USD reset trades), 20 deliverable FX forwards,
16 USD collars and eight physical Bermudan swaptions/callables with broken
coupons, notice and exercise fees. Notionals, basis, fixed rates, option strikes,
start dates and remaining maturities differ. Ten IRS pairs are exact economic
opposites; two of these pairs belong to separate legal agreements with the
same counterparty. Others are near-offset rather than exactly matched.

Five independent netting agreements bind three underlying credit names:
four bilateral active CSAs across EUR, USD and GBP and one inactive CSA.
Thresholds and MTA are asymmetric, with 1W/2W MPOR and same-currency collateral
index. The source simulation aggregation config explicitly includes USD and GBP
CSA observations. Symmetric closeout is selected; no forecast of cross-netting
is assumed. ORE's pre-existing source for CPTY_C has zero implied CVA in this
book, which is not a general statement about credit risk.

## Fresh native reference, 128 paths

The unchanged derived raw inputs were hashed (13 input files) before and
after native execution. Native elapsed wall time 18.87s; log confirms Pricing,
Cube, XVA Aggregation and XVA Reports succeeded. Explicit output coverage:

- 128 NPVs, 3,086 cashflows, 133 XVA rows.
- 1,327,232 trade cube coordinates and 51,845 net cube coordinates (81
  observations + t0, 128 paths). All ten exact IRS pairs' raw marks sum to
  zero at every coordinate; their legally separate agreement assignments
  remain separate.
- Gross absolute trade NPV EUR 50,703,762.99, net EUR 2,080,358.09.
- Native raw and net outputs are approximately 83MB in total with all reports.

| Netting agreement | Standalone trade CVA sum | Netted CVA | Peak absolute future collateral |
|---|---:|---:|---:|
| A-EUR-CSA | 545,156.89 | 8,156.77 | 285,799.02 |
| A-USD-CSA | 769,201.23 | 14,153.27 | 502,015.03 |
| B-EUR-CSA | 485,597.63 | 13,650.22 | 333,983.21 |
| B-GBP-CSA | 579,887.32 | 10,973.16 | 218,624.49 |
| C-UNCOLLATERALISED | 0.00 | 0.00 | 0.00 |

Native scope is independently tested via:
`INGOT_NATIVE_ORACLE=1 pytest -q tests/integration/novel_multicurrency/test_gross_offset_stress.py`.
The tests check output completeness rather than trusting native exit status.

## Current candidate boundaries

The full mixed book is not an ordinary INGOT CLI capability at the reviewed
checkpoint: the generic source planner explicitly rejects its unrepresented
active NPV parameters. This cannot be counted as a comparison of prices.

Separate test projections retain 84 swaps and all five legal agreements,
using the monthly CCS observation grid and ordinary CCS report controls.
With inactive CSAs but USD/GBP currency terms retained, exact checkpoint
`9d891bf4899d5630ef02e7d0a167413debceebd0` produced the complete deterministic
NPV/cashflow/additional-results artifacts but explicitly rejected XVA:
inactive CSA must be base-currency and zero-MPOR. Making all inactive CSA
terms EUR/EONIA is a separate supported fixture shape, not a correction to
the mixed active raw book. No cross-product or multi-currency collateral
claim follows from that projection.

### 84-swap, 128-path, 242-monthly-observation projection

A separately executed native baseline and raw-only INGOT checkout at `9d891bf`
used identical source hashes. The base-currency inactive projection produces:

* 84 NPVs and 2,210 cashflow rows. Maximum base NPV difference is EUR 0.000002;
  PV difference EUR 0.000000427. Six reported raw fixing values differ by
  up to 1.083436bp; effective coupon rates match. This remains a report
  semantics discrepancy rather than loss of price parity.
* All 89 XVA rows, including all five independent netting agreements, are
  byte-identical. All 2,602,068 trade-cube keys and 154,885 net-cube keys match.
  Mean absolute trade mark difference EUR 0.00000352, max EUR 1 on a mark
  near EUR 8.8m. No trade mark exceeds one float32 ULP + CSV precision. The
  32 net marks beyond their own ULP are all explained by actual constituent
  trade rounding plus one net ULP. No unexplained difference.
* 89 exposure files total 21,627 rows; max EPE/ENE/PFE difference EUR 1
  (integer display), Basel EE/EEPE EUR 0.01, no text differences.
* Illustrative native CLI wall time 20.0s; INGOT CLI 83.63s with full reports.
  Both ran under concurrent local workload; this is a stress observation,
  not a controlled comparative performance claim.

### Scaling limitation and proposed next step

A 1,024-path standalone core computation on the same 84 trades/242-date
observation grid returned successfully after 117.80s wall, 115.74s user CPU.
The post-run measurement script then failed to serialize its metrics because
its assumption of NumPy cube storage was wrong. No RSS or precise phase data
from that attempt is claimed. At 8,192 paths the monthly grid would contain
167,215,104 mark entries, each boxed Python-float cube approximately 5.35GB
(versus 1.34GB for float64-contiguous storage). The existing immutable tuple
cube contract additionally performs Python-level deflation and aggregation;
multiple full-sized copies aggravate the memory requirement. This is a useful
performance future-work priority, not a finding that numeric results are wrong.
No 8,192-path run performed because resource use would be disproportionate.
Proposed optimisation: preserve typed identity/shape/finiteness validation,
use read-only contiguous arrays for marks and numeraires, vectorise deflation
and grouped exposure reduction, avoid materialising unrequested report cubes,
then benchmark the fixed native-validated portfolio by phase before considering
path chunking. Exact PFE order statistic must not silently become a per-chunk
quantile average.

The corrected 128-path core-only measurement completed in 78.46s, peak
resident memory 499,384,320 bytes (476 MiB). Core has 2,612,736 entries
(including t0 on all paths, unlike sparse CSV). Inclusive phase timings:

| Phase | Seconds |
|---|---:|
| Conditional portfolio marks | 63.86 |
| FX calibration | 5.28 |
| Market assembly | 4.93 |
| Scenario generation | 1.21 |
| Net and trade exposure aggregation | 1.00 |
| IR calibration fits | 0.49 |
| Deflation | 0.34 |

Thus 8x path count increased observed core runtime only 1.50x; the major
low-path stress bottleneck is conditional valuation, not serialization or
random-number generation. Profile CCS and IRS mark loops separately before
choosing an optimisation; investigate reuse of market conditional-curve
queries and coupon scheduling among repeated dates/contract terms. Compact
cube storage removes a separate scaling constraint at higher path counts.

## Subsequent measured performance checkpoints

The original slow core path was optimized without changing the source book,
scenario axes, exposure definitions or XVA. The matched 84-swap, 1,024-path
checkpoints `6f93d58`, `52d4cec`, `cd44eeb` and `806111e` measured
112.318, 32.671, 15.148 and 11.335 seconds respectively. Their 20,901,888 raw
and stored marks, net/trade profiles, XVA values and source digests matched
bit-for-bit. See [performance](performance.md) for exact measured revisions,
inclusive phases and a separately recorded raw-digest caveat.

A fresh native ORE run at 2,048 paths (84 swaps, 243 dates, 41,803,776
INGOT marks) produced all 89 XVA rows byte-identical to INGOT. Native lean
CLI took 249.970s; INGOT core took 12.403s. The scopes differ: the native
run suppresses heavy cube exports, and the INGOT stopwatch excludes report
serialization. The matched original CLI comparison at 128 paths was
19.272s native vs 15.309s INGOT. Subsequent same-source INGOT report streaming
reduced peak RSS from 608.94 to 323.00 MiB while preserving all 109 output
files byte-for-byte.

These results concern the **84-swap unsecured projection**, not the full
128-trade heterogeneous active-CSA/exercise book. They establish neither
strict native pathwise parity nor general high-path portfolio throughput.
[Full performance evidence](performance.md) documents all boundaries.
