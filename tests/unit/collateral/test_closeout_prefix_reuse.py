from datetime import date, timedelta

from ingot.collateral import (
    CsaTerms,
    CloseoutSchedule,
    GapCashflowPaths,
    MarginEventSchedule,
    collateral_paths,
    collateralized_closeout_paths,
)
from ingot.collateral.margin import remuneration_factor
from ingot.scenario_identity import ScenarioIdentity


def test_81_alternative_defaults_match_independent_replay_with_delayed_settlement():
    """The shared prefix preserves each original per-default replay exactly."""
    path_count = 12
    asof = date(2025, 1, 1)
    dates = tuple(asof + timedelta(days=i) for i in range(84))
    defaults = dates[1:82]
    closeouts = dates[3:84]
    identity = ScenarioIdentity("prefix-replay", "EUR", "EUR", "risk_neutral",
                                asof, "ACT/365F", tuple(range(path_count)))
    values = tuple(
        tuple(75.0 + 0.4 * di + ((path * 7 + di * 3) % 19) - 9.0
              for path in range(path_count))
        for di in range(len(dates))
    )
    schedule = MarginEventSchedule(dates, defaults)
    closeout_schedule = CloseoutSchedule(defaults, closeouts)
    terms = CsaTerms(threshold_received=8, threshold_posted=5,
                     minimum_transfer_amount=1.25, settlement_lag_days=3,
                     remuneration_rate=0.037, currency="EUR")
    gap_rows = tuple(tuple(((event * 5 + path * 3) % 11 - 5) * 0.2
                           for path in range(path_count))
                     for event in range(len(defaults)))
    included = tuple((f"gap-{event}",) for event in range(len(defaults)))
    gaps = GapCashflowPaths(
        defaults, closeouts, gap_rows, "EUR", identity.path_ids, identity,
        "accumulated_to_closeout", "raw", "prefix-ns", "prefix-ledger",
        tuple(f"gap-{event}" for event in range(len(defaults))),
        "prefix-policy", included,
    )
    initial_vm = -12.5

    actual = collateralized_closeout_paths(
        dates, values, schedule, closeout_schedule, terms, gap_cashflows=gaps,
        identity=identity, netting_set="prefix-ns", initial_vm=initial_vm,
    )

    # This is the original independent replay: one ledger execution per
    # alternative default, with that event's call suppressed and its pending
    # transfers cancelled after due settlements.
    expected_frozen = []
    expected_exposure = []
    for event, (default, closeout) in enumerate(zip(defaults, closeouts)):
        default_index = dates.index(default)
        closeout_index = dates.index(closeout)
        states = collateral_paths(
            dates, values, schedule, terms, frozen_dates=(default,),
            cancel_pending_dates=(default,), stop_after=default,
            initial_vm=initial_vm,
        )
        frozen = tuple(
            amount * remuneration_factor(terms.remuneration_rate, (closeout - default).days)
            for amount in states.settled[default_index]
        )
        expected_frozen.append(frozen)
        expected_exposure.append(tuple(
            values[closeout_index][path] + gap_rows[event][path] - frozen[path]
            for path in range(path_count)
        ))

    assert actual.frozen_collateral == tuple(expected_frozen)
    assert actual.raw_exposure == tuple(expected_exposure)
