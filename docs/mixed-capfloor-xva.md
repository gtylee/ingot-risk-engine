# Mixed cap/floor and term IRS: common calibrated paths

The test `tests/integration/novel_multicurrency/test_mixed_capfloor_xva.py`
constructs an economically changed, three-trade portfolio on the pinned native
ORE Exposure source (revision `bf423b2bfe863914618ff8062a28c58038a0d0ab`).
It requests **NPV, cashflow, simulation and XVA** in the genuine configured
cross-asset model and pricing market. It uses 64 paths, seed 347, and the
original 81 future-date source grid. EUR is the model/reporting numeraire;
optionlets are USD, and the GBP fixed/term IRS uses its own selected foreign
projection/discount curves. Source files are staged independently for native
and INGOT and their raw hashes checked before and after both executions.
Neither native outputs nor precomputed states are runtime inputs.

## What is shared

The portfolio partitions into vanilla single-strike caps/floors and ordinary
same-currency fixed/IBOR swaps. Both product engines consume one source-calibrated
IR/FX marginal and identical full Sobol stream, model fingerprint, path IDs,
dates and domestic-measure numeraire. Source contracts determine each product's
currency and index. A cap/floor surface binds the actual configured volatility
reference, its underlying index projection and its explicitly selected stripping
discount curve; the latter need not be the trade's discount curve. Normal
absolute-strike bicubic term-vol stripping reuses the existing verified core
kernel. Dynamic optionlet volatility follows the selected static ConstantVariance
roll-down on the original volatility clock. Unsupported modes, missing curve
roles and non-represented contract terms fail closed. The mixed route uses
standard source index declarations and at-par trade/curve coupons; the
SHA-bound source guard rejects explicit index overrides and non-at-par modes
until the full calibration and IRS dependency graph supports them.

The ordinary NPV and cashflow report separately values the identical source
contracts on today's pricing curves, not the moved, simulated time-zero market.
The common mark cube is deflated once and netted by the source netting sets,
then exposure and static credit adjustment use that common stored cube. Scope
is the inactive-CSA static credit analytic, not active collateral/MPOR or a
full mixed-asset simulation. Additional-results and unrelated analytics remain
explicitly incomplete when requested. The original cap/floor/collar-only source route is
unchanged; mixed collateral, collars, settled/accrued optionlets, nonstandard
gearing/spreads/index lags and other unrepresented source terms are not claimed.

This case also exposed a genuine shared term-swap forward-period defect:
when the coupon fixing lag differs from the index lag, the old path helper
advanced the next fixing by the coupon lag. Using the same native-compatible
coupon forecast period as ordinary pricing fixes both ordinary and conditional
GBP marks. In the first probe the old GBP hedge CVA was EUR 3,235.74 instead of
3,239.31 and path mark errors reached EUR 708.06; after the change all marks
reconcile to serialized float32 rounding on the source grid. No fitted correction.

## Independent result

| Source trade | Local NPV | EUR NPV | Netting set |
|---|---:|---:|---|
| Short USD cap | -9,844.269954 USD | -8,693.763388 | CPTY_A |
| Long USD floor | 15,287.297706 USD | 13,500.660762 | CPTY_B |
| Receive-fixed GBP IRS | 123,627.310154 GBP | 152,262.007880 | CPTY_A |

All three native NPV rows and five XVA report rows match at reporting precision.
The same-net short cap reduces the hedge's standalone EUR 3,239.31 CVA to
**EUR 3,140.38** (EUR 98.93 of actual cross-product netting benefit). The other
floor net CVA is **EUR 414.48**. The native key sets agree for all 64 ordinary
cashflow rows, 15,555 raw-cube rows, 10,370 net-cube rows and five complete
82-date exposure reports. Raw and net cube amounts agree within 0.0001
monetary units at printed precision; flow PV differences are below 1e-7.
The complete 25,920 aggregation scenario values match within 1.1e-10.
Two deep-out-of-the-money sparse cube entries differ in subnormal float32
underflow (below 1e-40); all values on the union of sparse cube keys agree
within 3e-11. This is reported numerically rather than claiming byte-identical
sparse serialization or exact model parity outside the tested source scope.

Reproduce with `INGOT_NATIVE_ORACLE=1 pytest -q tests/integration/novel_multicurrency/test_mixed_capfloor_xva.py`
with the pinned native source/executable available. The oracle never enters the
INGOT data directory.

### As-of fixing boundary (independent observed-source mutations)

Native ORE CSVLoader retains past observations, but drops a raw fixing dated
on as-of when `implyTodaysFixings=Y` (pinned `OREData/ored/marketdata/csvloader.cpp`
loader condition). The mixed route now applies this identical loader policy to
both cap/floor and IRS contracts, instead of treating an ignored observation
as known history. The corresponding fresh source mutation appends a deliberately
changed USD3M observation of 4% under Y; native and INGOT forecast 0.7961% at
as-of and agree on the complete ordinary and deflated-cube/XVA reports.

Native FixingManager then overwrites fixings in each inclusive-start,
exclusive-end scenario interval `[previous, next)`. A supplied as-of value
is not frozen for all future marks. The common LGM fixing book now provides
an explicit `scenario_backfill` policy with direct unit evidence: the actual
loaded as-of observation determines the time-zero rate; subsequent rows use
the next-grid update's pseudo fixing. Other source adapters keep their existing
policy unless independently validated, and truly past observations remain fixed.

**Loaded as-of values under `implyTodaysFixings=N` are still outside the raw
mixed source gate.** Independent native probes showed that this also changes
TODAY'S yield and optionlet calibration helpers. A loaded 0.85% USD3M value
changes native discount factors by up to 1.68e-6 and stripped volatilities by up
to 6.85e-6 versus the implied source run; an extreme 4% loaded value prevented
native optionlet convergence. The present common calibration closure does not
bind observed today fixings into every dependent yield/model helper. Thus
supporting only downstream scenario backfill would be misleading. The native
0.85% observation mutation genuinely builds and runs all three trades and XVA;
INGOT explicitly rejects it before calibration/report publication. N without
an observed as-of value, and normal implied-Y cases, remain supported. An
explicit `fixingCutOffDate` also fails closed until its extra-observation source
contract is implemented.
