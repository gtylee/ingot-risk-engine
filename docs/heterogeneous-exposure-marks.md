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

## Actual source CLI and ordinary rows

The shared original linear LGM run now dispatches the generic active mixed
portfolio through one common calibrated market, mark grid, deflation and
static credit aggregation. The ordinary composer contributes typed
per-family NPV and cashflow rows from the same source-bound pricing role,
validates exact disjoint trade and cashflow coverage, then serializes each
report once. FX forward ordinary pricing reuses the generic cashflow
evaluation and pricing kernels (including native physical notional selection
and traded-pair conversion), rather than the original FX report's pinned
portfolio parser. The old separate cap/floor+IRS orchestration has been
superseded, not wrapped in compatibility imports.

Fresh actual six-trade source CLI: 0 exit and complete requested-analytics
manifest (INGOT 12.512s, independent native 3.565s). Six NPV rows,
139 cashflow rows, the 7,782 trade and 3,891 net marks, nine XVA rows
and all 82 dates in nine exposure profiles reconcile within native
rounding. All 2,739 sparse cube keys match; 6,480 scenario cells differ
by at most 9.58e-11. All six inactive CVA sensitivity and COLVA files are
byte-identical. Native unrequested auxiliary market/pricing log files are
not implied supported. The same source requesting additional results
was explicitly incomplete (255 at the recorded checkpoint): ordinary NPV/cashflows and all supported
simulation/XVA artifacts remain complete, but no additional-results file
is published and the manifest marks it unsupported. The later [core-complete
CLI contract](cli-compatibility.md#interpreting-completion) permits success
with such an explicit supplemental gap. Historical cashflow
publication is also explicitly outside this active-book scope.

### Static XVA request coverage gate

Zero-valued native report fields are not evidence that a requested
adjustment was calculated. The shared source preflight now runs before
calibration and validates active adjustment, credit, margin, exposure-mode,
closeout and allocation controls. Unsupported MVA, KVA, DIM/IM application,
COLVA/floor, dynamic credit and other active mechanisms reject before
publishing misleading totals. Requested DVA requires a selected own-credit
name; requested FVA requires both selected lending and borrowing curves.
Native name-driven DVA/funding remains supported even when their report
flags are N. The typed run and renderer both enforce actual requested-field
coverage: FVA means all six native funding result fields, not an invented
single CSV field or a zero placeholder.

Six raw mixed CLI source mutations (MVA, KVA, DIM, FVA without names,
DVA without its own-credit name, ApplyInitialMargin) now return 255 in
approximately 0.35s, with no computed report files. A separate native
four-trade FRA/overnight source with explicitly requested DVA and FVA and
valid source names completes both engines: all six XVA rows reconcile
exactly, every native funding field is nonzero somewhere, and the scope
receipt explicitly maps the three requested adjustments to the computed
native fields. 42 focused semantic/request guards pass; architecture
findings zero.

## FRA, averaged overnight and compounded overnight partition

The common source-ID partition now accepts the existing bounded FRA and
overnight coupon kernels, including explicitly fixed-only swap legs. The
selected products consume the same assembled pricing/simulation roles,
calibrated paths and numeraire as the term swaps, optionlets and FX forwards.
The standalone supplied-path FRA diagnostic is still restricted to its entire
source book, and the original standalone detailed report route retains its
curve/calibration outputs. This is not a claim that arbitrary mixed term/ON
basis swaps or optional-exercise legs are supported.

Fresh native, unmodified source-input contract: nine trades over three
netting sets (including EUR FRA, USD averaged and compound overnight, EUR/USD
IRS, FX forwards, cap and seasoned collar), 16 paths and 81 dates. Actual
CLI status 0, 9 NPV and 200 cashflow rows, 11,673 trade and 3,891 net marks
within native float32 storage precision, 12 XVA rows matching exactly at
reporting precision, all exposure profiles, sparse cube and scenario keys
matching. Candidate 13.868s and independent native 3.841s. No oracle output
was present or consumed at candidate runtime.

## CCS on the common calibrated portfolio

A source-selected CCS contract subset now consumes the identical LGM marginal
pricing market as term IRS, FRA/overnight, FX forwards and cap/floor/collars.
Generic ordinary CCS NPV/cashflow rows share the original compiler and ledger.
The common marginal defers the standalone full CCS calibration closure: one
source market and one fitted path set, including the original configured Sobol
coordinates of the omitted trailing factors. The specialised
all-swap active CSA path is unchanged. This common route is still static
unsecured credit, not active CSA or an exercise-policy claim.

The independent raw-input-only 12-trade book includes EUR, USD and GBP cash
flows, plain and FX-reset CCS, EUR/GBP term IRS, FX forwards, USD cap/collar,
EUR FRA and USD averaged and compounded overnight legs. Tests run the actual
configured CLI before independent native ORE. Both finish status 0 with 12
NPVs, 298 flow rows, 15,564 raw trade marks, 3,891 net marks and 15 XVA
rows. All XVA rows agree at native display precision; cube, scenario and
exposure reports pass the same storage/report precision contracts as the
smaller book. Runtime 14.810s INGOT / 3.957s native.

The expanded test includes TARGET contractual accrual dates that fall on UK
bank holidays: both a plain CCS and a GBP term swap fix on 2018-05-04 for
accrual starting 2018-05-07. The compiler follows native FloatingRateCoupon
Preceding semantics even with a zero contractual lag, instead of the bare
index's Following convention, and uses the common native coupon forecast
period. FX-linked wrapped coupon reports now distinguish the bare index
fixingValue from the effective at-par economic coupon, as ORE does; the
coupon amount and PV are unchanged. No native result values are used in
runtime construction.
