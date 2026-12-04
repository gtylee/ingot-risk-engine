# Discrete cash variation margin and closeout

This module implements signed, raw, same-currency cash variation margin on explicit
date grids. Inputs use `[date, path]` layout. Dates must be supplied for every
observation, margin call, settlement, default and closeout; no interpolation,
clipping or extrapolation is performed.

The typed adapter accepts only `TradeMarkCube` values with an explicit
`ScenarioIdentity`, `NettingAssignments`, and expected identity from the caller.
It requires exact identity equality (including run, measure, clock and ordered
path IDs), trade assignment order, exact date grids, and agreement among mark,
CSA, base and measure currencies. `DiscountedMarkCube` inputs are rejected.
The adapter aggregates only the named netting set before calling the pure ledger.
It does not create a new scenario identity or connect to CVA/DVA.

The public values divide the boundary into six contracts:

| Type | Contents and axes |
| --- | --- |
| `CsaTerms` | Scalar active-CSA terms and one required currency. Thresholds, MTA, settlement lag and remuneration default to zero. |
| `MarginEventSchedule` | Exact `[date]` observation grid and on-grid call dates after the opening date. |
| `CollateralStatePaths` | Settled, pending and target currency amounts in `[date,path]`; standalone ledgers may omit identity, while the adapter attaches it. |
| `CloseoutSchedule` | Paired ordered default and closeout dates, with closeout no earlier than default. |
| `GapCashflowPaths` | Raw accumulated net gap amounts in `[default_event,path]`, with currency, date axes and scenario identity. |
| `CollateralizedCloseoutPaths` | Raw closeout exposure and frozen collateral in `[default_event,path]`, retaining both date axes. |

The zero `CsaTerms` defaults do not make the currency optional: an empty
currency is rejected. The caller selects whether an active CSA applies; this
package has no active/inactive flag. `initial_vm` is a separate optional ledger
argument and defaults to zero.

## Accepted mechanics

For netting value `V`, the signed target is

`C* = max(V - threshold_received, 0) - max(-V - threshold_posted, 0)`.

At each scheduled call, a transfer is the target less settled collateral and all
pending transfers. A transfer is initiated when its absolute amount is at least
the single symmetric minimum transfer amount. Settled balances accrue using the
effective annual remuneration rate `r` as the cumulative factor
`(1 + r) ** (days / 365)`. This keeps accrual unchanged when the observation grid
is refined. Rates at or below -100% are rejected because they do not produce
positive factors. Due transfers settle before the day's call. A zero-day transfer
settles on the call date. There is no initial
call at the first grid date. An optional existing initial VM balance is carried
from that first date and accrues under the same rule.

Each default date represents a separate hypothetical scenario. At that date,
due settlements are applied before that date's call and only that date's new
call is suppressed.
Earlier survival calls still apply, including calls on prior default dates in a
batched schedule. Unsettled transfers are cancelled and calls stop for that
scenario. The settled balance accrues to the exact closeout date. Raw closeout
exposure is the closeout-date value plus
the supplied gap cashflows over `(default, closeout]`, less the accrued frozen
balance. Default and closeout dates remain distinct in the output so callers can
index default probabilities by default and apply any closeout-date deflation
outside this module.

Gap cashflows enter through `GapCashflowPaths`, with event dates, ordered path
IDs, currency and `ScenarioIdentity`. The only accepted convention is
`accumulated_to_closeout`: each amount is already accumulated over the gap and
is added once at closeout. The only accepted deflation status is `raw`; already
numeraire-deflated gap cashflows are rejected. Identity, currency, dates and
path order must match the raw values and closeout schedule exactly.

## Input limits

The kernel accepts terms for an active cash VM CSA in one currency with scalar
received/posted thresholds, one symmetric MTA, calendar-day settlement lag and
scalar effective annual remuneration rate. CSA active/inactive selection is
outside this kernel; inactive CSA treatment and directional MTAs are unsupported.
Initial margin, independent amounts, haircuts, cross-currency collateral,
unsupported rounding, and an absent exact event date are rejected or outside the
input model. CSA account closure after portfolio maturity is unsupported; the
caller must provide any account-close event policy explicitly. Collateral is
carried through the final supplied grid date unless a caller applies such a
policy. This module does not bridge to the existing direct CVA integration.
Direct `compute_cva_dva` accepts `DeflatedExposureProfiles`; collateral closeout
returns raw exposure paths in a separate type. Probability indexing and any
selected closeout-date deflation remain the caller’s responsibility.

## Independent reference status

The historical PythonORE reference (`e2dff507ce68d30a8f23aa067f4a7112270bf635`)
contains pointwise collateral and MPOR helpers. Those routines are diagnostics
for overlapping simple cases only; their old approximation and interpolation
behavior do not define these accepted mechanics. No old engine is imported into
INGOT, and reference outputs are not replayed or fitted.
