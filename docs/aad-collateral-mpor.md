# Differentiable collateral and MPOR plan

This note describes the deliberately small first step for PyTorch/AAD around
cash variation margin.  It is a differentiation kernel, not a second
collateral model.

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

The tape rejects exact threshold and MTA ties.  At those kinks there is no
unique ordinary derivative, so a caller must use directional bumps or a
policy-specific method instead of receiving a misleading gradient.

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

## Exercise policy

Exercise is not made differentiable by this first kernel.  A frozen exercise
decision can be represented by feeding the resulting cashflows/marks through
the same replay boundary.  Recalculated exercise, notice, settlement and
optimal-stopping policies are separate discrete decisions and need their own
policy tape and acceptance tests; silently applying a straight-through
gradient would be incorrect.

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
