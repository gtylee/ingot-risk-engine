# Differentiable frozen-policy collateral and MPOR

This implemented opt-in component differentiates cash variation-margin and
exact-date closeout arithmetic under a selected native ledger policy. It is
not a second collateral model, a derivative across discrete switches, or a
complete XML CSA/AAD dispatch.

## Boundary with the native ledger

`ingot.collateral.margin.collateral_paths` remains the source of truth for the
economics and the event ordering:

1. remuneration is accrued;
2. transfers due on the date settle;
3. the scheduled call is evaluated against the signed target balance and all
   pending transfers;
4. MTA is applied to the residual; and
5. a transfer is settled immediately or stored until its exact due date.

`build_frozen_collateral_tape` first runs that ordinary ledger.  It records
the selected target side, active-transfer mask, settlement dates and
remuneration factors.  `replay_frozen_collateral` then replays only the
arithmetic on those selected branches using either NumPy or a float64 Torch
graph.  It does not differentiate the boolean decisions.

The tape rejects true threshold and positive-MTA ties, and a live zero
balance when pay/receive remuneration spreads differ.  Zero thresholds on
both sides and zero MTA are linear, rather than artificial kinks. At a true
kink a caller must use directional bumps or a policy-specific method instead
of receiving a misleading gradient. Settlement lag is resolved as calendar
days to an exact grid date, not as an array-row offset.

## MPOR and closeout

`build_frozen_mpor_tape` creates one alternative ledger tape per default event.
The default-date call is suppressed, transfers pending at default are
cancelled after due settlement, and the settled balance is accrued to the
exact closeout date with the native remuneration convention.  The closeout
date must be on the supplied grid.  `replay_frozen_mpor` combines that frozen
collateral with the closeout mark and, optionally, a graph-bearing matrix of
gap cashflows that has already been accumulated to closeout.

The kernel intentionally does **not** infer an MPOR horizon, FX conversion,
discounting, credit probabilities or gap-payment policy.  Those remain typed
inputs owned by the existing closeout/XVA layers.  In particular, the caller
must retain the provenance and accumulation policy carried by
`GapCashflowPaths`.

`ingot.aad_mpor_xva.prepare_mpor_xva` binds these choices to the native
`GapCashflowPaths`, `NumerairePaths` and `DefaultProbabilityIncrements`. It
runs the native closeout, exact-date deflation and unilateral CVA/DVA first,
and refuses the plan if the replay does not reproduce them. The graph takes
an already-netted `[date,path]` mark matrix, optionally graph-bearing
numeraires and accumulated gap amounts, deflates once at the closeout date,
and applies each default-date probability weight to the separate positive
and negative path exposures. A live credit-bearing zero exposure is rejected.

The native CRN regression uses two opposite-direction GBP swaps, 64 paths,
two actual-date MPOR events and four initial-curve zero nodes. Native runs
are independently rebuilt after each bump; the test checks identical state
coordinates, stable margin branches and exposure signs, and CVA/DVA gradient
agreement at two central bump sizes. Both intervals end before the first
coupon. A separate typed nonzero gap test covers the paid-amount gradient.
This is a correctness-first single-netting-set, exact-date closeout route;
shared-prefix/chunked MPOR tapes and differentiated gap-accumulation factors
are future improvements, not performance claims. It is not yet connected to
ordinary CLI source dispatch or ORE's distinct source-specific symmetric
MPOR route.

## Exercise policy

`ingot.aad_exercise` now accepts the native physical exercise result and
event-conditional fee/coupon arrays. Preparation verifies the selected
payments against the native dated ledger; replay masks by the native stopping
event while preserving graph-bearing conditional cashflow arithmetic. Native
six-notice fee and coupon paths reconcile exactly. A distinct reference case
with one exercised and one lapsed path uses actual reruns with bumped
notionals and the same model paths; the exercise choices are checked before
comparing discounted payment gradients. Native decision ties are explicitly
rejected by the local-stability guard; a small positive or negative change
around the tie changes the native rule. Recalculated optimal-stopping policy,
regression refitting, pre-notice marks, and producing arbitrary graph-bearing
conditional payments are not implemented by this selector. Nor does it add
partial exercise support beyond what the native product represents. Those
must use separate policy-aware risk methods and tests rather than silently
reporting a straight-through derivative.

## Acceptance gates

- Native settled, pending and target paths match on stable branches.
- Native closeout snapshots and MPOR exposure match when gap cashflows are
  supplied unchanged.
- Stable central bumps agree with Torch derivatives away from thresholds,
  MTA ties, defaults and exercise boundaries.
- Exact threshold/MTA cases fail closed with a clear error.
- NumPy replay remains available without installing Torch.
- Graph-bearing marks and gap cashflows retain gradients; CSA terms, fixing
  rates, default dates and policy choices remain frozen explicitly.

These gates preserve the existing ORE/native ledger as the oracle and avoid
creating a parallel financial model merely to expose AAD.
