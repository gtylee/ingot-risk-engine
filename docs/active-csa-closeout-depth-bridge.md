# Active CSA default/closeout depth bridge design

This is a separate follow-up to the current depth-one `ActualDate/Symmetric`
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

The first calculation kernel is deliberately restricted to the verified
`StickyDate/NonePay/NoLag` tuple. It takes margin marks from depth zero, settles
NoLag calls on valuation dates, reads exposure from explicit depth one, and
deflates that raw closeout value by the paired default-date numeraire once.
It does not yet produce closeout marks for the mixed product book or publish
the full active-CSA XVA report. The report adapter must bind exercise lifecycle
identity and product-specific closeout marks before the kernel can be used by
the public entrypoint.

## Latest native probe

The four-path fresh native `exercise32` producer completed with 32 trades, 81
default dates, 4 scenarios, and depth 0/1 pairs for every non-asof cell. The
active-CSA netting profiles had nonzero future collateral. That establishes the
native source fixture and paired rawcube shape only.

An independent candidate StickyDate term-swap pricer was then compared against
the same native rawcube. Its first term-swap cell did not match: for
`IRS-00-0`, default `2016-05-06`, closeout `2016-05-20`, sample 1, candidate
depth one was `-243249.07207032514` versus native `-235412.2656` (absolute
gap `7836.806470325129`). The candidate ordinary default mark was
`-236671.0371348987` versus native depth zero `-236806.25`. This is an
economic/pricing discrepancy, not float32 storage error. The candidate route
was not wired into public active NoLag XVA and the comparison is not accepted
as parity. Investigate the source StickyDate valuation state and path-to-sample
mapping before adding a closeout route. The 32-trade exercise lifecycle is also
not yet frozen into candidate closeout marks.

## Acceptance evidence

Use one fresh raw-input producer for native ORE and the candidate. First prove
that default and closeout depths preserve the same 4-path identities and that
all 10,400 trade/date/path raw keys are covered. Then compare the source
selected closeout marks, settled and pending collateral, signed gap amounts,
and EPE/ENE/PFE/CVA/DVA/net outputs. Include a case with a payment inside the
lag interval for each supported signed-flow mode. Keep depth-one results and
depth-aware results as separate reports until each has native parity.
