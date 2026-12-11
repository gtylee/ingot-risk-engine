from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

import QuantLib as ql
import pytest

from ingot.domain import CapFloorTrade, FXForward, RunRequest, Swap, SwapLeg, ValuationContext
from ingot.lifecycle import (
    AsOfPaymentTreatment,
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
    aggregate_paid_ledger,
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
        projected_fixings={fixing: 0.02},
        asof_payment_treatment=AsOfPaymentTreatment.PENDING)
    state = initial_state(plan, identity(1), 1)
    assert state.fixings[fixing].status == FixingStatus.PROJECTED

    locked = advance(plan, state, PathObservation(ASOF, fixings={fixing: 0.025}))
    assert locked.fixings[fixing].status == FixingStatus.LOCKED
    assert locked.fixings[fixing].value == pytest.approx(0.025)

    later = date(2025, 1, 3)
    plan = compile_lifecycle(
        (trade,), ASOF, missing_today_fixing=MissingTodayFixing.PROJECT,
        projected_fixings={fixing: 0.02},
        asof_payment_treatment=AsOfPaymentTreatment.PENDING,
        observation_dates=tuple(sorted(set(plan.observation_dates) | {later})))
    state = advance(plan, initial_state(plan, identity(1), 1),
                    PathObservation(ASOF, fixings={fixing: 0.025}))
    changed_projection = advance(
        plan, state, PathObservation(later, projected_fixings={fixing: 0.07}))
    assert changed_projection.fixings[fixing].value == pytest.approx(0.025)
    assert changed_projection.fixings[fixing].status == FixingStatus.LOCKED


def test_asof_settled_opening_and_pending_asof_fixing_order_are_explicit():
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
    floating_id = CashflowId("SAME_DAY", 1, 1)
    assert plan.asof_payment_treatment == AsOfPaymentTreatment.SETTLED
    assert fixed_id not in state.remaining_cashflow_ids
    assert floating_id in state.remaining_cashflow_ids
    assert state.paid_ledger[0].cashflow_id == fixed_id
    assert state.paid_ledger[0].payment_date == ASOF
    assert state.paid_ledger[0].signed_amount == pytest.approx(-20_333.3333333333)
    assert state.fixings[key].status == FixingStatus.LOCKED
    assert state.fixings[key].source == "explicit asof projection"
    assert reset_state(plan, identity(2), 2).paid_ledger == state.paid_ledger

    after_opening = advance(plan, state, PathObservation(ASOF, fixings={key: 0.019}))
    assert after_opening.paid_ledger == state.paid_ledger
    assert after_opening.fixings[key].value == pytest.approx(0.018)

    pending_plan = compile_lifecycle(
        (trade,), ASOF, missing_today_fixing="project", projected_fixings={key: 0.018},
        asof_payment_treatment=AsOfPaymentTreatment.PENDING)
    pending = initial_state(pending_plan, identity(2), 2)
    assert fixed_id in pending.remaining_cashflow_ids
    settled = advance(pending_plan, pending, PathObservation(ASOF, fixings={key: 0.019}))
    assert fixed_id not in settled.remaining_cashflow_ids
    assert settled.fixings[key].value == pytest.approx(0.019)
    assert settled.paid_ledger[0].cashflow_id == fixed_id


def test_history_is_required_and_missing_today_policy_is_explicit():
    historical = floating_trade(start=date(2024, 1, 2), end=date(2025, 1, 2))
    with pytest.raises(MissingFixingError, match="missing historical fixing"):
        compile_lifecycle((historical,), ASOF)

    today = floating_trade()
    with pytest.raises(MissingFixingError, match="missing asof fixing"):
        compile_lifecycle((today,), ASOF)
    with pytest.raises(MissingFixingError, match="asof-settled opening requires"):
        compile_lifecycle((today,), ASOF, missing_today_fixing="project")
    plan = compile_lifecycle(
        (today,), ASOF, missing_today_fixing="project",
        asof_payment_treatment=AsOfPaymentTreatment.PENDING)
    assert plan.missing_today_fixing == MissingTodayFixing.PROJECT


def test_fx_maturity_and_settlement_are_exact_and_signed_legs_are_paid_once():
    maturity = date(2025, 1, 6)
    settlement = date(2025, 1, 8)
    trade = FXForward("FX", "CP", "NS", maturity, "EUR", 1_000_000, "USD", 1_080_000)
    with pytest.raises(UnsupportedLifecycleError, match="explicitly resolved convention-adjusted settlement date"):
        compile_lifecycle((trade,), ASOF)
    plan = compile_lifecycle((trade,), ASOF, fx_settlement_dates={"FX": settlement})
    same_day = [event for event in plan.events if event.event_date == maturity]
    assert [event.kind for event in same_day] == [EventKind.MATURITY]
    settlement_events = [event for event in plan.events if event.event_date == settlement]
    assert [event.kind for event in settlement_events] == [EventKind.SETTLEMENT]

    result = replay_path(plan, identity(3), 3, (
        PathObservation(ASOF), PathObservation(maturity), PathObservation(settlement)))
    assert result.remaining_cashflow_ids == ()
    assert [(row.currency, row.signed_amount) for row in result.paid_ledger] == [
        ("EUR", 1_000_000), ("USD", -1_080_000)]
    assert len({row.cashflow_id for row in result.paid_ledger}) == 2


def test_cash_fx_fixing_locks_once_and_pays_net_in_settlement_currency():
    fixing_date = date(2025, 1, 6)
    value_date = date(2025, 1, 8)
    payment_date = date(2025, 1, 10)
    trade = FXForward("NDF", "CP", "NS", value_date, "EUR", 1_000_000,
                      "USD", 1_080_000, "Cash", "USD", "FX-ECB-EUR-USD",
                      fixing_date, payment_date)
    plan = compile_lifecycle((trade,), ASOF,
                             fx_settlement_dates={trade.trade_id: payment_date})
    assert [(event.kind, event.event_date) for event in plan.events] == [
        (EventKind.FIXING, fixing_date), (EventKind.MATURITY, value_date),
        (EventKind.SETTLEMENT, payment_date)]
    result = replay_path(plan, identity(3), 3, (
        PathObservation(ASOF),
        PathObservation(fixing_date, {("FX-ECB-EUR-USD", fixing_date): 1.2}),
        PathObservation(value_date), PathObservation(payment_date)))
    assert result.remaining_cashflow_ids == ()
    assert [(row.currency, row.signed_amount) for row in result.paid_ledger] == [
        ("USD", 1_200_000), ("USD", -1_080_000)]


@pytest.mark.parametrize("index,rate", [("FX-ECB-EUR-USD", 1.2),
                                         ("FX-ECB-USD-EUR", 1 / 1.2)])
def test_cash_fx_replay_normalizes_inverse_index_to_contract_pair(index, rate):
    fixing_date, value_date, payment_date = date(2025, 1, 6), date(2025, 1, 8), date(2025, 1, 10)
    trade = FXForward("NDF", "CP", "NS", value_date, "EUR", 1_000_000,
                      "USD", 1_080_000, "Cash", "USD", index, fixing_date, payment_date)
    plan = compile_lifecycle((trade,), ASOF, fx_settlement_dates={"NDF": payment_date})
    result = replay_path(plan, identity(3), 3, (
        PathObservation(ASOF), PathObservation(fixing_date, {(index, fixing_date): rate}),
        PathObservation(value_date), PathObservation(payment_date)))
    assert sum(row.signed_amount for row in result.paid_ledger) == pytest.approx(120_000)


@pytest.mark.parametrize("index,rate", [("FX-ECB-EUR-USD", 0.0),
                                         ("FX-ECB-EUR-GBP", 1.2)])
def test_cash_fx_replay_rejects_invalid_fixing(index, rate):
    fixing_date, value_date, payment_date = date(2025, 1, 6), date(2025, 1, 8), date(2025, 1, 10)
    trade = FXForward("NDF", "CP", "NS", value_date, "EUR", 1_000_000,
                      "USD", 1_080_000, "Cash", "USD", index, fixing_date, payment_date)
    plan = compile_lifecycle((trade,), ASOF, fx_settlement_dates={"NDF": payment_date})
    with pytest.raises(LifecycleError, match="FX fixing"):
        replay_path(plan, identity(3), 3, (
            PathObservation(ASOF), PathObservation(fixing_date, {(index, fixing_date): rate}),
            PathObservation(value_date), PathObservation(payment_date)))


def test_cash_fx_replay_rejects_missing_fixing():
    fixing_date, value_date, payment_date = date(2025, 1, 6), date(2025, 1, 8), date(2025, 1, 10)
    trade = FXForward("NDF", "CP", "NS", value_date, "EUR", 1_000_000,
                      "USD", 1_080_000, "Cash", "USD", "FX-ECB-EUR-USD",
                      fixing_date, payment_date)
    plan = compile_lifecycle((trade,), ASOF, fx_settlement_dates={"NDF": payment_date})
    with pytest.raises(MissingFixingError, match="missing fixing"):
        replay_path(plan, identity(3), 3, (
            PathObservation(ASOF), PathObservation(fixing_date),
            PathObservation(value_date), PathObservation(payment_date)))


def test_fx_settlement_resolves_from_native_convention_adjusted_value_date(tmp_path):
    convention_file = tmp_path / "conventions.xml"
    convention_file.write_text(
        "<Conventions><FX><SourceCurrency>EUR</SourceCurrency>"
        "<TargetCurrency>USD</TargetCurrency><SpotDays>2</SpotDays>"
        "<PointsFactor>10000</PointsFactor>"
        "<AdvanceCalendar>TARGET</AdvanceCalendar></FX></Conventions>")
    trade = FXForward("FX_CONVENTION", "CP", "NS", date(2025, 1, 3),
                      "EUR", 1_000_000, "USD", 1_080_000)
    request = RunRequest(
        ValuationContext(ASOF, "EUR"), (trade,), tmp_path, tmp_path, tmp_path / "market.txt",
        None, tmp_path / "curve.xml", convention_file, tmp_path / "market-config.xml", "default", {},
        fx_settlement_dates={trade.trade_id: date(2025, 1, 7)})
    plan = compile_lifecycle((trade,), ASOF, request=request)
    assert plan.fx_settlement_dates[trade.trade_id] == date(2025, 1, 7)
    maturity = next(event for event in plan.events if event.kind == EventKind.MATURITY)
    settlement = next(event for event in plan.events if event.kind == EventKind.SETTLEMENT)
    assert maturity.event_date == trade.maturity
    assert settlement.event_date == date(2025, 1, 7)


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
    cashflow = plan.cashflows[0]
    key_a = (scenario, 10, "NS", cashflow.pay_date, "EUR")
    key_b = (scenario, 20, "NS", cashflow.pay_date, "EUR")
    expected_a = cashflow.notional * cashflow.accrual * (0.01 + cashflow.spread)
    expected_b = cashflow.notional * cashflow.accrual * (0.03 + cashflow.spread)
    assert abs(aggregate_paid_ledger(path_a)[key_a] - expected_a) <= 1e-10
    assert abs(aggregate_paid_ledger(path_b)[key_b] - expected_b) <= 1e-10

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
    assert all(row.payment_date <= ASOF for row in state.paid_ledger)
    assert CashflowId("FLOAT", 0, 1) not in state.remaining_cashflow_ids
    assert CashflowId("FLOAT", 0, 2) not in state.remaining_cashflow_ids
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
                          historical_fixings=cap_history,
                          asof_payment_treatment=AsOfPaymentTreatment.PENDING)
        misses = _compile_contracts.cache_info().misses
        compile_lifecycle((trade_equal, cap), ASOF, missing_today_fixing="project",
                          historical_fixings=cap_history,
                          asof_payment_treatment=AsOfPaymentTreatment.PENDING)
        assert _compile_contracts.cache_info().hits == 1
        assert _compile_contracts.cache_info().misses == misses
        assert ql.Settings.instance().evaluationDate == sentinel
    finally:
        ql.Settings.instance().evaluationDate = original


def test_schedule_compilation_uses_contract_currency_or_explicit_request_context(monkeypatch, tmp_path):
    import ingot.lifecycle.events as events

    captured_cashflow_contexts = []
    compile_cashflow_specs = events.compile_cashflow_specs

    def capture_cashflows(request):
        captured_cashflow_contexts.append(request.context)
        return compile_cashflow_specs(request)

    monkeypatch.setattr(events, "compile_cashflow_specs", capture_cashflows)

    usd_leg = replace(
        leg("fixed", date(2025, 1, 8), date(2025, 7, 8), tenor="6M", fixed_rate=0.02),
        currency="USD",
    )
    usd_swap = Swap("USD_SWAP", "CP", "NS", (usd_leg,))
    usd_plan = compile_lifecycle((usd_swap,), ASOF)
    assert captured_cashflow_contexts[-1] == ValuationContext(ASOF, "USD")
    assert usd_plan.cashflows[0].currency == "USD"

    request = RunRequest(
        ValuationContext(ASOF, "CHF"), (usd_swap,), tmp_path, tmp_path,
        tmp_path / "market.txt", None, tmp_path / "curve.xml",
        tmp_path / "conventions.xml", tmp_path / "market-config.xml", "default", {},
    )
    compile_lifecycle((usd_swap,), ASOF, request=request)
    assert captured_cashflow_contexts[-1] == request.context


def test_lifecycle_does_not_fabricate_a_currency_for_fx_only_or_mixed_contracts(monkeypatch):
    import ingot.lifecycle.events as events

    def unexpected_contract_compilation(*args, **kwargs):
        raise AssertionError("FX-only lifecycle must not invent a schedule context")

    monkeypatch.setattr(events, "compile_cashflow_specs", unexpected_contract_compilation)
    monkeypatch.setattr(events, "compile_capfloor_contracts", unexpected_contract_compilation)
    fx = FXForward("FX_ONLY", "CP", "NS", date(2025, 1, 6), "USD", 100, "GBP", 80)
    plan = compile_lifecycle((fx,), ASOF, fx_settlement_dates={"FX_ONLY": fx.maturity})
    assert plan.cashflows == ()
    assert plan.capfloor_contracts == ()

    usd_leg = replace(
        leg("fixed", date(2025, 1, 8), date(2025, 7, 8), tenor="6M", fixed_rate=0.02),
        currency="USD",
    )
    eur_leg = replace(usd_leg, currency="EUR")
    mixed = Swap("MIXED", "CP", "NS", (usd_leg, eur_leg))
    with pytest.raises(UnsupportedLifecycleError, match="explicit RunRequest context"):
        compile_lifecycle((mixed,), ASOF)


def test_replay_rejects_state_after_terms_dates_or_policy_change():
    base_leg = leg("fixed", ASOF, date(2025, 7, 2), tenor="6M", fixed_rate=0.02)
    trade = Swap("DIGEST", "CP", "NS", (base_leg,))
    plan = compile_lifecycle((trade,), ASOF)
    state = initial_state(plan, identity(8), 8)

    larger = replace(trade, legs=(replace(base_leg, notional=2_000_000),))
    later_payment = replace(trade, legs=(replace(base_leg, end=date(2025, 8, 2)),))
    changed_terms = compile_lifecycle((larger,), ASOF)
    changed_dates = compile_lifecycle((later_payment,), ASOF)
    changed_policy = compile_lifecycle(
        (trade,), ASOF, asof_payment_treatment=AsOfPaymentTreatment.PENDING)
    for other_plan in (changed_terms, changed_dates, changed_policy):
        assert other_plan.semantic_digest != plan.semantic_digest
        with pytest.raises(LifecycleError, match="semantic plan digest"):
            advance(other_plan, state, PathObservation(ASOF))


def test_paid_ledger_aggregates_per_path_and_mpor_uses_open_closed_boundaries():
    default_date = date(2025, 1, 6)
    closeout_date = date(2025, 1, 8)
    trades = (
        FXForward("ASOF", "CP", "NS-ASOF", ASOF, "EUR", 10, "USD", 11),
        FXForward("AT_DEFAULT", "CP", "NS-DEFAULT", default_date, "EUR", 100, "USD", 120),
        FXForward("AT_CLOSEOUT", "CP", "NS-CLOSEOUT", closeout_date, "EUR", 300, "USD", 360),
    )
    settlements = {trade.trade_id: trade.maturity for trade in trades}
    plan = compile_lifecycle(trades, ASOF, fx_settlement_dates=settlements)
    scenario = identity(9)
    state = initial_state(plan, scenario, 9)
    assert len(state.paid_ledger) == 2  # asof is settled at opening
    state = advance(plan, state, PathObservation(ASOF))
    assert len(state.paid_ledger) == 2  # the same-day replay step pays nothing twice
    state = advance(plan, state, PathObservation(default_date))
    state = advance(plan, state, PathObservation(closeout_date))

    assert all(row.identity == scenario and row.path_id == 9 for row in state.paid_ledger)
    interval = aggregate_paid_ledger(state, start_date=default_date, end_date=closeout_date)
    assert aggregate_paid_ledger(state, start_date=ASOF, end_date=ASOF) == {}
    expected_eur = (scenario, 9, "NS-CLOSEOUT", closeout_date, "EUR")
    expected_usd = (scenario, 9, "NS-CLOSEOUT", closeout_date, "USD")
    assert abs(interval[expected_eur] - 300.0) <= 1e-10
    assert abs(interval[expected_usd] + 360.0) <= 1e-10
    assert all(key[3] > default_date for key in interval)
    assert all(key[2] == "NS-CLOSEOUT" for key in interval)


def test_duplicate_ids_and_unsupported_trade_lifecycle_actions_fail_closed():
    trade = floating_trade()
    with pytest.raises(LifecycleError, match="trade_id values must be unique"):
        compile_lifecycle((trade, trade), ASOF, missing_today_fixing="project")
    with pytest.raises(UnsupportedLifecycleError, match="only Swap, FXForward, FXSwap and CapFloorTrade"):
        compile_lifecycle((object(),), ASOF)
