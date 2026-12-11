# Active CSA default/closeout depth bridge design

This work extends the prior depth-one `ActualDate/Symmetric`
route. It does not change the shared scenario-mark lane. Stage one now proves
that pinned native ORE publishes paired default/closeout depths for the
four-path active-CSA exercise book under `StickyDate/NonePay/NoLag`, and adds a
typed pair plus a NoLag profile kernel. The 32-trade full strict gate still has
an ordinary NPV residual (about 1.3e-5 against a 2.1e-6 tolerance); the paired
cube comparison is an independent economic result and does not waive it.

## Typed boundary

Add a source-bound `MporDefaultCloseoutPair` that carries:

- the unchanged `ScenarioIdentity`, ordered path IDs, trade IDs, base currency,
  and model fingerprint;
- the depth-zero default-date `DiscountedMarkCube`;
- one selected closeout-date mark slice per default date, with the requested
  closeout dates and explicit depth index recorded;
- source hashes for the simulation model, selected CSA, and any payment ledger.

Validate that both cubes have identical trade/path order and model identity,
that each default/closeout date pair is ordered, and that every requested
closeout slice exists. A missing or independently generated closeout slice is
unsupported. Do not infer a depth from an array position or synthesize one by
shifting a date index. Exercise trades also require a lifecycle-state digest
covering the default-date decisions reused at closeout.

## Calculation order

1. Replay margin calls and settlements once from the depth-zero default-date
   cube and source `NettingSetTerms`. Freeze each path's legally settled and
   pending collateral state at default using the selected native convention.
2. Read the portfolio's selected closeout value from the explicit closeout
   depth. Do not use that value to rewrite any pre-default margin call.
3. Resolve only source-bound paid-flow rows in `(default, closeout]`, apply the
   requested `NonePay`, `WePay`, `TheyPay`, or `BothPay` sign policy, and accrue
   them with the source remuneration/FX factors. If a product family lacks a
   paid-flow ledger, fail closed for flow modes that require it.
4. Apply collateral and signed gap cashflows in closeout-date coordinates,
   then pass the resulting typed closeout exposure to the existing XVA
   integrator with an explicit valuation-date/numeraire contract. Deflate once;
   never combine an already-deflated default cube value with a raw closeout
   mark without an adapter that proves their coordinates.

`StickyDate`, `ActualDate`, and `NoLag` select different default/closeout date
pairs and remain distinct input modes. `StickyDate` keeps the source observation
date pairing; `ActualDate` uses the legal calendar lag. Native ORE acceptance
must independently prove which flow modes each mode accepts before the adapter
claims support.

The verified mark route is deliberately restricted to the
`StickyDate/NonePay/NoLag` tuple. It takes default margin marks from depth zero,
settles NoLag calls on valuation dates, reads exposure marks from explicit
depth one, and deflates that raw closeout value by the paired default-date
numeraire once. A typed heterogeneous closeout-mark entrypoint supports term
swaps, CCS, FX forwards, simple FRAs, and cap/floors. The public linear XVA
route now emits paired raw trade-cube depths and depth-aware net exposure for
active CSA sets, then uses those exposures in CVA/DVA aggregation. This route
remains bounded to the tested ordinary 28-trade subset; exercise lifecycle
closeout identity and fees are not claimed.

## Latest native probe

The four-path fresh native `exercise32` producer completed with 32 trades, 81
default dates, 4 scenarios, and depth 0/1 pairs for every non-asof cell. The
active-CSA netting profiles had nonzero future collateral. That establishes the
native source fixture and paired rawcube shape only.

The original exploratory comparison showed a large first-cell mismatch. This
was traced to generating moving curve nodes at the default date/time instead of
the closeout scenario date/time. The fix now builds nodes from the closeout
scenario and interpolates them using the retained default valuation date with
fixed as-of geometry. The separate fixing-update schedule uses only ordered
default observations, excluding closeout dates from pseudo-fixing backfills.
Closeout FX is read at the closeout row. Native depth zero is compared as
`NPV / N(default)`; depth one is compared as raw closeout NPV and is divided by
the paired default numeraire once when building exposure.

The rerun passed **6,480 term-swap cells** (10 trades) with zero float32
tolerance violations. The same comparison then passed CCS (8), FX forward
(4), FRA (2), and cap/floor (4) marks, for **18,144 default/closeout cells**
across 28 trades, 81 date pairs, four paths, and both depths. Depth-zero
candidate marks are converted to the native `NPV / N(default)` cube coordinate;
depth-one candidate marks match raw closeout NPV. This verifies these product
mark partitions only. The 32-trade exercise state is not yet frozen into
candidate closeout marks.

## NoLag 28-trade aggregation probe

A fresh native producer and candidate used the identical 28-trade ordinary
subset of the mixed book, excluding the four exercise trades at source staging.
For active CSAs, NoLag margin replay uses depth-zero default marks, while
closeout exposure uses depth-one raw marks rounded to float32, divided per
trade by the paired default-date numeraire, then netted. This order follows the
pinned `CubeInterpretation::getCloseOutNpv` and `NettedExposureCalculator`
source. Inactive netting sets continue to use default marks.

The candidate matched native CVA/DVA at reported-cent precision for all five
netting sets; all active `ExpectedCollateral` profile points met the existing
0.010001 bound. One inactive-net PFE point remained outside that strict bound:
2022-02-07, candidate 58,684.9375 versus native 58,684.97 (difference
0.0325). No tolerance was changed. The focused native test records this as an
expected strict-profile failure after validating the CVA and collateral
comparisons. This is bounded 28-trade aggregation evidence; it does not verify
exercise lifecycle or 32-trade XVA. Public reporting retains the pointwise PFE
residual as a disclosed scope gap.

## Public route integration and scope

The public source CLI selects active NoLag requests through the typed report
request and runs the StickyDate closeout mark bridge for supported ordinary
product families. Paired cube metadata identifies depth meaning and the
default/closeout date pairs. Unsupported flow modes, exercise closeout state,
and products without a native-backed closeout pricer remain fail-closed. The
separate classic `xvaSensitivity` dispatch can build its source sensitivity
base when standalone `xva` is inactive; this does not imply that this
sensitivity request supports NoLag.

Known bounded gaps remain: full raw FX smile BFRR source support is absent;
exercise trades are excluded from the 28-trade NoLag parity evidence. A
separate fresh raw-input regression now validates compounded overnight
cap/floor raw-state marks, but it does not add those products to this NoLag
closeout route. A separate payment-bearing `ActualDate/BothPay` comparison
reconciles 291 aggregate rows with exact-cent CVA/DVA; maximum residuals are
€0.02, €0.12, €0.50, and €0.11 for the compared aggregate measures. Native
pathwise VM and closeout marks are not exposed, so this is not pathwise
collateral or closeout parity. The strict inactive-net PFE profile point
differs by €0.0325 at approximately €58.7k. Keep it visible in diagnostics
rather than changing acceptance tolerances.

## Acceptance evidence

Use one fresh raw-input producer for native ORE and the candidate. First prove
that default and closeout depths preserve the same 4-path identities and that
all 10,400 trade/date/path raw keys are covered. Then compare the source
selected closeout marks, settled and pending collateral, signed gap amounts,
and EPE/ENE/PFE/CVA/DVA/net outputs. Include a case with a payment inside the
lag interval for each supported signed-flow mode. Keep depth-one results and
depth-aware results as separate reports until each has native parity.
