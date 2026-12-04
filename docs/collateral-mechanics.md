# Discrete cash variation margin and closeout

This module implements signed, raw, same-currency cash variation margin on explicit
date grids. Inputs use `[date, path]` layout. Dates must be supplied for every
observation, margin call, settlement, default and closeout; no interpolation,
clipping or extrapolation is performed.

## Accepted mechanics

For netting value `V`, the signed target is

`C* = max(V - threshold_received, 0) - max(-V - threshold_posted, 0)`.

At each scheduled call, a transfer is the target less settled collateral and all
pending transfers. A transfer is initiated when its absolute amount is at least
the minimum transfer amount. Settled balances accrue at the CSA remuneration
rate using simple Actual/365 between supplied dates. Due transfers settle before
the day's call. A zero-day transfer settles on the call date. There is no initial
call at the first grid date. An optional existing initial VM balance is carried
from that first date and accrues under the same rule.

At default, due settlements are first applied; that day's new call is suppressed.
Unsettled transfers are cancelled and calls stop. The settled balance accrues to
the exact closeout date. Raw closeout exposure is the closeout-date value plus
the supplied gap cashflows over `(default, closeout]`, less the accrued frozen
balance. Default and closeout dates remain distinct in the output so callers can
index default probabilities by default and apply any closeout-date deflation
outside this module.

## Input limits

The accepted CSA is cash VM in one currency with scalar received/posted
thresholds, MTA, calendar-day settlement lag and scalar remuneration rate.
Initial margin, independent amounts, haircuts, cross-currency collateral,
unsupported rounding, and an absent exact event date are rejected or outside the
input model. CSA account closure after portfolio maturity is not inferred; the
caller must provide any account-close event policy explicitly. Collateral is
carried through the final supplied grid date unless a caller applies such a
policy. This module does
not bridge to the existing direct CVA integration. It returns raw exposures
only; probability indexing and discounting remain the caller’s responsibility.

## Independent reference status

The historical PythonORE reference (`e2dff507ce68d30a8f23aa067f4a7112270bf635`)
contains pointwise collateral and MPOR helpers. Those routines are diagnostics
for overlapping simple cases only; their old approximation and interpolation
behavior do not define these accepted mechanics. No old engine is imported into
INGOT, and reference outputs are not replayed or fitted.
