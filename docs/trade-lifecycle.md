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

Plans have a semantic digest over resolved trade terms, schedules, fixing
inputs, event dates, FX settlement dates, and lifecycle policies. Each replay
state retains that digest, and `advance` rejects a state if any of those plan
inputs change.

## Fixing rules

Fixings are keyed by the normalized raw index name and fixing date. A fixing
with a date before as-of must be present in `historical_fixings`. A fixing on
as-of is required by default. Set `missing_today_fixing="project"` to allow
an as-of projection; the same-day fixing event locks that projection if no
actual observation is supplied. Future fixing events require an observation
on their exact date. Once historical or locked, a fixing cannot be replaced
by later path projections. Floating spread is added only when the payment
amount is calculated.

`asof_payment_treatment="settled"` is the default opening convention:
payments dated before or on as-of are in the opening paid ledger, and only
payments after as-of remain. As-of fixing events are resolved before any
as-of payment is recorded. Use `"pending"` when the caller needs to supply an
actual same-day observation first; those payments settle on the exact as-of
replay step. A settled opening therefore needs each as-of fixing in history or
as an explicit projection when projection is allowed. Payments in a later
interval follow `(start, end]`, so a payment on the default/start date is
excluded and one on the closeout/end date is included.

For cap/floors, the event carries the compiled optionlet schedule. Index
accrual determines the fixing projection, while coupon accrual determines
the paid amount. Expiry is recorded on the contract end date; payment remains
on the optionlet payment date.

## EUR swap example

This synthetic swap has a future floating coupon whose fixing is due on the
as-of date. The example selects `pending` so replay can record the same-day
observation before settlement.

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
swap = Swap(trade_id="EUR_SWAP", counterparty="CP", netting_set="NS", legs=(
    SwapLeg(payer=True, currency="EUR", notional=1_000_000, leg_type="fixed", start=asof,
        end=date(2026, 1, 2),
            tenor="1Y", calendar="TARGET", convention="MF", term_convention="MF", day_count="ACT/360",
            fixed_rate=0.02),
    SwapLeg(payer=False, currency="EUR", notional=1_000_000, leg_type="float", start=date(2025, 1, 6),
            end=date(2026, 1, 6), tenor="6M", calendar="TARGET", convention="MF", term_convention="MF",
            day_count="ACT/360",
            index=index, spread=0.001),
))
fixing = FixingKey(index=index, fixing_date=asof)
plan = compile_lifecycle(
    trades=(swap,), asof=asof,
    projected_fixings={fixing: 0.018},
    missing_today_fixing=MissingTodayFixing.PROJECT,
    asof_payment_treatment="pending",
)
identity = ScenarioIdentity(
    run_id="demo", base_currency="EUR", measure_currency="EUR", measure="NPV", clock_reference_date=asof,
    day_counter="Actual/365 Fixed", path_ids=(0,))
state = initial_state(plan=plan, identity=identity, path_id=0)
state = advance(plan=plan, state=state,
    observation=PathObservation(observation_date=asof, fixings={fixing: 0.019}))
assert state.fixings[fixing].status == FixingStatus.LOCKED
assert state.fixings[fixing].value == 0.019
```

Replay state is immutable and scoped to one `ScenarioIdentity` path ID. A
fresh `initial_state` or `reset_state` restores historical fixings and
initially paid cashflows without retaining another path's realizations.
Payments in `(t, t+1]` are represented by their exact payment event dates;
each cashflow ID leaves `remaining_cashflow_ids` once and contributes one
signed amount to the per-path ledger. Each entry retains its scenario identity,
path ID, netting set, payment date, and currency. `aggregate_paid_ledger`
groups those entries on the same dimensions and can select an MPOR interval.
Payer amounts are negative and receiver amounts are positive.

## Supported scope

Lifecycle compilation supports the existing fixed/floating swap, FX forward,
and single-strike cap/floor trade types. For an FX forward, pass the matching
`RunRequest` to resolve its settlement date from the configured spot-day
convention and advance calendar, or pass an already-resolved
`fx_settlement_dates` mapping keyed by trade ID. Compilation fails closed when
the explicit settlement date is missing; it never assumes `maturity` is the
settlement date. The plan retains contractual maturity and adjusted settlement
as separate events, and both currency legs pay on settlement.

Exercise, cancellation, and amendment events are unsupported and fail closed
when an unsupported trade type is compiled. Lifecycle replay consumes path
observations only; curve rebuilding and market repricing remain separate
operations.
