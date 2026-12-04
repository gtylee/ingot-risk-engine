from __future__ import annotations

from datetime import date

import QuantLib as ql
import pytest

from ingot.domain import CapFloorTrade, FXForward, Swap, SwapLeg
from ingot.lifecycle import (
    CashflowId,
    EventKind,
    FixingKey,
    FixingStatus,
    MissingFixingError,
    MissingTodayFixing,
    OffGridEventError,
    OffGridPolicy,
    LifecycleError,
    PathObservation,
    UnsupportedLifecycleError,
    advance,
    compile_lifecycle,
    initial_state,
    replay_path,
    reset_state,
)
from ingot.scenario_identity import ScenarioIdentity


ASOF = date(2025, 1, 2)
INDEX = "EUR-EURIBOR-6M"


def leg(kind: str, start: date, end: date, *, tenor: str, payer: bool = True,
        fixed_rate: float | None = None, index: str | None = None,
        spread: float = 0.0, fixing_days: int = 2) -> SwapLeg:
    return SwapLeg(payer, "EUR", 1_000_000, kind, start, end, tenor, "TARGET",
                   "MF", "MF", "ACT/360", fixed_rate, index, spread, fixing_days)


def floating_trade(*, start: date = date(2025, 1, 6), end: date = date(2026, 1, 6),
                   trade_id: str = "FLOAT", spread: float = 0.001) -> Swap:
    return Swap(trade_id, "CP", "NS", (leg("float", start, end, tenor="6M", payer=False,
                                              index=INDEX, spread=spread),))


def identity(*path_ids: int) -> ScenarioIdentity:
    return ScenarioIdentity("run", "EUR", "EUR", "NPV", ASOF, "Actual/365 Fixed", path_ids)


def test_projected_fixing_locks_once_and_later_projection_cannot_change_it():
    trade = floating_trade()
    fixing = FixingKey(INDEX, ASOF)
    plan = compile_lifecycle(
        (trade,), ASOF, missing_today_fixing=MissingTodayFixing.PROJECT,
        projected_fixings={fixing: 0.02})
    state = initial_state(plan, identity(1), 1)
    assert state.fixings[fixing].status == FixingStatus.PROJECTED

    locked = advance(plan, state, PathObservation(ASOF, fixings={fixing: 0.025}))
    assert locked.fixings[fixing].status == FixingStatus.LOCKED
    assert locked.fixings[fixing].value == pytest.approx(0.025)

    later = date(2025, 1, 3)
    plan = compile_lifecycle(
        (trade,), ASOF, missing_today_fixing=MissingTodayFixing.PROJECT,
        projected_fixings={fixing: 0.02},
        observation_dates=tuple(sorted(set(plan.observation_dates) | {later})))
    state = advance(plan, initial_state(plan, identity(1), 1),
                    PathObservation(ASOF, fixings={fixing: 0.025}))
    changed_projection = advance(
        plan, state, PathObservation(later, projected_fixings={fixing: 0.07}))
    assert changed_projection.fixings[fixing].value == pytest.approx(0.025)
    assert changed_projection.fixings[fixing].status == FixingStatus.LOCKED


def test_same_day_fixing_precedes_payment_and_payment_at_asof_starts_unpaid():
    fixed = leg("fixed", date(2024, 1, 2), ASOF, tenor="1Y", payer=True, fixed_rate=0.02)
    floating = leg("float", date(2025, 1, 6), date(2025, 7, 6), tenor="6M",
                   payer=False, index=INDEX)
    trade = Swap("SAME_DAY", "CP", "NS", (fixed, floating))
    key = FixingKey(INDEX, ASOF)
    plan = compile_lifecycle((trade,), ASOF, missing_today_fixing="project",
                             projected_fixings={key: 0.018})
    asof_events = [event for event in plan.events if event.event_date == ASOF]
    assert [event.kind for event in asof_events] == [EventKind.FIXING, EventKind.PAYMENT]

    state = initial_state(plan, identity(2), 2)
    fixed_id = CashflowId("SAME_DAY", 0, 1)
    assert fixed_id in state.remaining_cashflow_ids
    result = advance(plan, state, PathObservation(ASOF))
    assert fixed_id not in result.remaining_cashflow_ids
    assert result.paid_ledger[0].cashflow_id == fixed_id
    assert result.paid_ledger[0].signed_amount == pytest.approx(-20_333.3333333333)
    assert result.fixings[key].status == FixingStatus.LOCKED
    assert result.fixings[key].source == "explicit asof projection"


def test_history_is_required_and_missing_today_policy_is_explicit():
    historical = floating_trade(start=date(2024, 1, 2), end=date(2025, 1, 2))
    with pytest.raises(MissingFixingError, match="missing historical fixing"):
        compile_lifecycle((historical,), ASOF)

    today = floating_trade()
    with pytest.raises(MissingFixingError, match="missing asof fixing"):
        compile_lifecycle((today,), ASOF)
    plan = compile_lifecycle((today,), ASOF, missing_today_fixing="project")
    assert plan.missing_today_fixing == MissingTodayFixing.PROJECT


def test_fx_maturity_and_settlement_are_exact_and_signed_legs_are_paid_once():
    maturity = date(2025, 1, 6)
    trade = FXForward("FX", "CP", "NS", maturity, "EUR", 1_000_000, "USD", 1_080_000)
    plan = compile_lifecycle((trade,), ASOF)
    same_day = [event for event in plan.events if event.event_date == maturity]
    assert [event.kind for event in same_day] == [EventKind.MATURITY, EventKind.SETTLEMENT]

    result = replay_path(plan, identity(3), 3, (
        PathObservation(ASOF), PathObservation(maturity)))
    assert result.remaining_cashflow_ids == ()
    assert [(row.currency, row.signed_amount) for row in result.paid_ledger] == [
        ("EUR", 1_000_000), ("USD", -1_080_000)]
    assert len({row.cashflow_id for row in result.paid_ledger}) == 2


def test_capfloor_has_fixing_payment_and_expiry_events_with_distinct_accruals():
    trade = CapFloorTrade(
        "CAP", "CP", "NS", "EUR", INDEX, "cap", 1, 1_000_000, 0.02,
        0.001, 1.0, ASOF, date(2026, 1, 2), "6M", "TARGET", "MF", "MF",
        "ACT/365F", "ACT/360", 2)
    key = FixingKey(INDEX, date(2024, 12, 30))
    plan = compile_lifecycle((trade,), ASOF, historical_fixings={key: 0.04})
    kinds = {event.kind for event in plan.events}
    assert {EventKind.FIXING, EventKind.PAYMENT, EventKind.EXPIRY}.issubset(kinds)
    contract = plan.capfloor_contracts[0]
    row = contract.optionlets[0]
    assert row.index_accrual != row.coupon_accrual


def test_capfloor_replay_uses_signed_gearing_and_paid_coupon_accrual():
    trade = CapFloorTrade(
        "NEG_GEAR_CAP", "CP", "NS", "EUR", INDEX, "cap", 1, 1_000_000,
        0.02, 0.001, -1.0, ASOF, date(2025, 7, 2), "6M", "TARGET", "MF", "MF",
        "ACT/365F", "ACT/360", 2)
    history_key = FixingKey(INDEX, date(2024, 12, 30))
    plan = compile_lifecycle((trade,), ASOF, historical_fixings={history_key: -0.03})
    contract = plan.capfloor_contracts[0]
    row = contract.optionlets[0]
    result = replay_path(plan, identity(6), 6, (
        PathObservation(ASOF), PathObservation(row.pay_date)))
    assert result.remaining_cashflow_ids == ()
    assert result.paid_ledger[0].signed_amount == pytest.approx(
        1_000_000 * row.coupon_accrual * 0.011)


def test_exact_grid_rejects_off_grid_events_or_explicitly_inserts_them():
    trade = floating_trade(start=date(2025, 1, 7), end=date(2025, 7, 7))
    key = FixingKey(INDEX, date(2025, 1, 3))
    projection = {key: 0.02}
    with pytest.raises(OffGridEventError, match="off the observation grid"):
        compile_lifecycle((trade,), ASOF, projected_fixings=projection,
                          observation_dates=(ASOF, date(2025, 7, 7)))

    plan = compile_lifecycle((trade,), ASOF, projected_fixings=projection,
                             observation_dates=(ASOF, date(2025, 7, 7)),
                             off_grid_policy=OffGridPolicy.INSERT)
    assert key.fixing_date in plan.observation_dates
    state = initial_state(plan, identity(4), 4)
    state = advance(plan, state, PathObservation(ASOF))
    with pytest.raises(OffGridEventError, match="skipped exact lifecycle event"):
        advance(plan, state, PathObservation(date(2025, 7, 7)))


def test_path_isolation_replay_and_reset_keep_paid_and_fixing_state_separate():
    trade = floating_trade(start=date(2025, 1, 7), end=date(2025, 7, 7))
    fixing = FixingKey(INDEX, date(2025, 1, 3))
    plan = compile_lifecycle((trade,), ASOF, projected_fixings={fixing: 0.02})
    scenario = identity(10, 20)
    path_a = replay_path(plan, scenario, 10, (
        PathObservation(ASOF), PathObservation(fixing.fixing_date, fixings={fixing: 0.01}),
        PathObservation(date(2025, 7, 7))))
    path_b = replay_path(plan, scenario, 20, (
        PathObservation(ASOF), PathObservation(fixing.fixing_date, fixings={fixing: 0.03}),
        PathObservation(date(2025, 7, 7))))
    assert path_a.paid_ledger[0].signed_amount != path_b.paid_ledger[0].signed_amount
    assert path_a.fixings[fixing].value == pytest.approx(0.01)
    assert path_b.fixings[fixing].value == pytest.approx(0.03)
    assert path_a.path_id == 10 and path_b.path_id == 20

    reset = reset_state(plan, scenario, 10)
    assert reset.remaining_cashflow_ids == initial_state(plan, scenario, 10).remaining_cashflow_ids
    assert reset.paid_ledger == ()
    assert reset.fixings[fixing].status == FixingStatus.PROJECTED


def test_initially_paid_cashflows_are_removed_and_signed_history_is_retained():
    trade = floating_trade(start=date(2024, 1, 2), end=date(2026, 1, 2))
    # The first schedule coupon pays before asof. Its fixing date is also before asof.
    history = {("EUR-EURIBOR-6M", date(2023, 12, 28)): 0.03,
               ("EUR-EURIBOR-6M", date(2024, 6, 28)): 0.035,
               ("EUR-EURIBOR-6M", date(2024, 12, 30)): 0.04}
    plan = compile_lifecycle((trade,), ASOF, historical_fixings=history)
    state = initial_state(plan, identity(5), 5)
    assert all(row.payment_date < ASOF for row in state.paid_ledger)
    assert CashflowId("FLOAT", 0, 1) not in state.remaining_cashflow_ids
    assert any(record.status == FixingStatus.HISTORICAL for record in state.fixings.values())


def test_compile_does_not_change_quantlib_global_evaluation_date_and_caches_contract_content():
    from ingot.lifecycle.events import _compile_contracts

    trade_a = floating_trade()
    trade_equal = floating_trade()
    cap = CapFloorTrade(
        "CAP_CACHE", "CP", "NS", "EUR", INDEX, "cap", 1, 1_000_000,
        0.02, 0.0, 1.0, ASOF, date(2025, 7, 2), "6M", "TARGET", "MF", "MF",
        "ACT/360", "ACT/360", 2)
    cap_history = {FixingKey(INDEX, date(2024, 12, 30)): 0.02}
    original = ql.Settings.instance().evaluationDate
    sentinel = ql.Date(15, 3, 2001)
    try:
        ql.Settings.instance().evaluationDate = sentinel
        _compile_contracts.cache_clear()
        compile_lifecycle((trade_a, cap), ASOF, missing_today_fixing="project",
                          historical_fixings=cap_history)
        misses = _compile_contracts.cache_info().misses
        compile_lifecycle((trade_equal, cap), ASOF, missing_today_fixing="project",
                          historical_fixings=cap_history)
        assert _compile_contracts.cache_info().hits == 1
        assert _compile_contracts.cache_info().misses == misses
        assert ql.Settings.instance().evaluationDate == sentinel
    finally:
        ql.Settings.instance().evaluationDate = original


def test_duplicate_ids_and_unsupported_trade_lifecycle_actions_fail_closed():
    trade = floating_trade()
    with pytest.raises(LifecycleError, match="trade_id values must be unique"):
        compile_lifecycle((trade, trade), ASOF, missing_today_fixing="project")
    with pytest.raises(UnsupportedLifecycleError, match="only Swap, FXForward and CapFloorTrade"):
        compile_lifecycle((object(),), ASOF)
