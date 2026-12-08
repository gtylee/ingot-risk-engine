# Source-selected heterogeneous conditional portfolio marks

The source portfolio is partitioned by actual product and leg/index
semantics. Each partition retains exact original trade IDs and the whole
portfolio digest; no rewritten or temporary sub-portfolios are used.
Every component consumes the same `ExposureLinearCalibratedRun`
and returns `ExposureLinearPortfolioMarks` (trade ID, [date,path] marks,
maturity, ordered scenario identity and model fingerprint). A single
composition step validates identity, dates, model, active maturity and
exact disjoint source coverage before netting. Unsupported source families
reject the entire request before any partial pricing.

The first generic conditional adapter implements source-selected ordinary
same-currency fixed/Ibor swaps, physical FX forwards, and scalar-strike
caps/floors/collars. The cap/floor and term swap partition and mark
functions are shared with the existing mixed cap/floor+IRS route.
Selected pricing engines, raw source hashes, explicit standard index
conventions, optionlet surface roles, static ConstantVariance decay,
source fixing cutoff and physical FX settlement conventions are guarded.
The FX forward source parser resolves the actual convention and requires
the represented Following settlement adjustment (other business-day
convention shapes reject rather than silently replace source terms).
Expired trades remain outside the new active-book route.

## Independent first source gate

A six-trade book staged from the pinned native Exposure input contains
EUR and USD term IRSs, opposite-direction EUR/USD forwards, a USD cap and
a seasoned USD collar, interleaved in source order and assigned to three
unsecured netting sets; two nets mix product families. One common calibrated
run uses 16 paths on the 81 original future observation dates. Candidate is
executed before independent native ORE on a separate identical raw tree,
with no runtime reference outputs.

| Check | Result |
|---|---|
| Source complete trade identities | 6/6 |
| Native deflated trade cube | 7,782 keyed marks, largest difference 0.0156 (native float32 rounding) |
| Native net cube | 3,891 keyed marks, constituent-rounding budget |
| CVA/DVA | All 9 trade/net rows match native reporting precision |
| Candidate common calibration, marks and credit | 12.402s |
| Fresh native whole process | 3.777s |

These measurements demonstrate economic composition, not native engine
performance parity: INGOT's test directly calls the common marks and
existing exposure/credit kernels and publishes no ordinary or CLI reports.
Native output is used only as the independent oracle. The existing
mixed cap/floor+IRS native regression passes all four cases, 23 focused
source/identity guard tests pass, and architecture findings are zero.

The generic dispatch is intentionally not a complete product or report
engine. FRA/overnight, FX options, CCS, exercise and collateral must
attach their independently validated partitions before their combinations
can be accepted. The new interface does not claim support merely from
market assembly. A wider FX cross-currency and settlement-convention
native comparison, ordinary report composition, and the central static
XVA/CLI dispatcher integration remain explicit follow-on work.
