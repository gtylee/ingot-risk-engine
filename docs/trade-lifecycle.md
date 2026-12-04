# Trade lifecycle replay

INGOT lifecycle compilation turns existing trade contracts into exact fixing,
payment, settlement, maturity, and expiry events. It uses the market layer's
`CashflowSpec` and cap/floor contract schedule, so lifecycle compilation does
not create another payment contract or reprice a market.

`compile_lifecycle` caches schedule compilation by the immutable trade and
convention values. Its plan carries the as-of date, fixing requirements,
historical inputs, optional projections, and a date grid. Every event on or
after as-of must be represented by an exact grid date. The default `reject`
policy errors on an off-grid event; `insert` explicitly adds event dates to
the returned grid. Neither policy interpolates observations.

## Fixing rules

Fixings are keyed by the normalized raw index name and fixing date. A fixing
with a date before as-of must be present in `historical_fixings`. A fixing on
as-of is required by default. Set `missing_today_fixing="project"` to allow
an as-of projection; the same-day fixing event locks that projection if no
actual observation is supplied. Future fixing events require an observation
on their exact date. Once historical or locked, a fixing cannot be replaced
by later path projections. Floating spread is added only when the payment
amount is calculated.

For cap/floors, the event carries the compiled optionlet schedule. Index
accrual determines the fixing projection, while coupon accrual determines
the paid amount. Expiry is recorded on the contract end date; payment remains
on the optionlet payment date.

## EUR swap example

This synthetic swap has a future floating coupon whose fixing is due on the
as-of date. The state starts with a projection, then records the observed rate
before any same-day payments are processed.

```python
from datetime import date

from ingot.domain import Swap, SwapLeg
from ingot.lifecycle import (
    FixingKey, FixingStatus, MissingTodayFixing, PathObservation,
    advance, compile_lifecycle, initial_state,
)
from ingot.scenario_identity import ScenarioIdentity

asof = date(2025, 1, 2)
index = "EUR-EURIBOR-6M"
swap = Swap("EUR_SWAP", "CP", "NS", (
    SwapLeg(True, "EUR", 1_000_000, "fixed", asof, date(2026, 1, 2),
            "1Y", "TARGET", "MF", "MF", "ACT/360", fixed_rate=0.02),
    SwapLeg(False, "EUR", 1_000_000, "float", date(2025, 1, 6),
            date(2026, 1, 6), "6M", "TARGET", "MF", "MF", "ACT/360",
            index=index, spread=0.001),
))
fixing = FixingKey(index, asof)
plan = compile_lifecycle(
    (swap,), asof,
    projected_fixings={fixing: 0.018},
    missing_today_fixing=MissingTodayFixing.PROJECT,
)
identity = ScenarioIdentity(
    "demo", "EUR", "EUR", "NPV", asof, "Actual/365 Fixed", (0,))
state = initial_state(plan, identity, 0)
state = advance(plan, state, PathObservation(asof, fixings={fixing: 0.019}))
assert state.fixings[fixing].status == FixingStatus.LOCKED
assert state.fixings[fixing].value == 0.019
```

Replay state is immutable and scoped to one `ScenarioIdentity` path ID. A
fresh `initial_state` or `reset_state` restores historical fixings and
initially paid cashflows without retaining another path's realizations.
Payments in `(t, t+1]` are represented by their exact payment event dates;
each cashflow ID leaves `remaining_cashflow_ids` once and contributes one
signed amount to the paid ledger. Payer amounts are negative and receiver
amounts are positive.

## Supported scope

Lifecycle compilation supports the existing fixed/floating swap, FX forward,
and single-strike cap/floor trade types. FX forwards settle both currency
legs on the contractual maturity date. Exercise, cancellation, and amendment
events are unsupported and fail closed when an unsupported trade type is
compiled. Lifecycle replay consumes path observations only; curve rebuilding
and market repricing remain separate operations.
