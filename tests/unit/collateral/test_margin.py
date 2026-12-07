from datetime import date, timedelta
import math

import pytest

from ingot.collateral import (CsaTerms, MarginEventSchedule, CloseoutSchedule,
                             GapCashflowPaths, target_collateral, collateral_paths,
                             collateralized_closeout_paths, PathwiseFixingLedger)
from ingot.scenario_identity import ScenarioIdentity

D = lambda n: date(2025, 1, n)


def scenario_identity(asof, npaths=1, currency="EUR"):
    return ScenarioIdentity("collateral-test", currency, currency, "risk_neutral",
                            asof, "ACT/365", tuple(range(npaths)))


def gap_paths(defaults, closes, amounts, identity):
    included = tuple(("manual-gap",) if any(value != 0 for value in row) else () for row in amounts)
    return GapCashflowPaths(defaults, closes, amounts, identity.base_currency,
                            identity.path_ids, identity, "accumulated_to_closeout", "raw",
                            "ns-test", "ledger-test", ("manual-gap",), "manual-policy", included)


def test_signed_threshold_targets():
    csa = CsaTerms(10, 20, currency="EUR")
    assert [target_collateral(x, csa) for x in (40, 10, -20, -50)] == [30, 0, 0, -30]


def test_mta_boundary_and_pending_netting_and_zero_lag():
    dates = (D(1), D(2), D(3), D(4))
    values = ((0, 0, 0), (5, 10, 15), (2, 0, 5), (2, 0, 5))
    schedule = MarginEventSchedule(dates, (D(2), D(3)))
    result = collateral_paths(dates, values, schedule, CsaTerms(minimum_transfer_amount=10, currency="EUR"))
    assert result.settled[1] == (0, 10, 15)  # below, equal, above MTA
    assert result.settled[2] == (0, 0, 5)  # below-MTA return held back; equal-MTA return transfers
    assert result.pending[2] == (0, 0, 0)


def test_lag_remuneration_and_sign_reversal():
    dates = (D(1), D(2), D(3), D(4))
    schedule = MarginEventSchedule(dates, (D(2), D(3)))
    values = ((0,), (100,), (-100,), (-100,))
    result = collateral_paths(dates, values, schedule,
                              CsaTerms(settlement_lag_days=1, remuneration_rate=.365, currency="EUR"))
    assert result.pending[1] == (100,)
    assert result.settled[2] == (100,)
    assert result.pending[2] == (-200,)  # target reverses against settled balance
    daily = 1 + .365 / 365
    assert result.settled[3] == pytest.approx((100 * daily - 200,))


def test_no_initial_call_and_default_cancels_pending_and_freezes_balance():
    dates = (D(1), D(2), D(3), D(4))
    schedule = MarginEventSchedule(dates, (D(2), D(3)))
    csa = CsaTerms(settlement_lag_days=2, remuneration_rate=.365, currency="EUR")
    closeout = CloseoutSchedule((D(3),), (D(4),))
    identity = scenario_identity(D(1))
    gap = gap_paths(closeout.default_dates, closeout.closeout_dates, ((7,),), identity)
    out = collateralized_closeout_paths(dates, ((50,), (100,), (200,), (210,)), schedule,
                                        closeout, csa, gap_cashflows=gap, identity=identity,
                                        netting_set="ns-test")
    assert out.frozen_collateral == ((0,),)  # call from day 2 is still pending and cancelled
    assert out.raw_exposure == ((217,),)


def test_initial_vm_is_carried_at_t0_without_an_initial_call():
    dates = (D(1), D(2), D(3))
    schedule = MarginEventSchedule(dates, (D(2),))
    result = collateral_paths(dates, ((100,), (100,), (100,)), schedule,
                              CsaTerms(currency="EUR"), initial_vm=40)
    assert result.settled == ((40,), (100,), (100,))
    assert result.pending == ((0,), (0,), (0,))


def test_value_grid_horizon_does_not_infer_csa_account_closure():
    dates = (D(1), D(2), D(3))
    schedule = MarginEventSchedule(dates, (D(2),))
    result = collateral_paths(dates, ((0,), (10,), (10,)), schedule, CsaTerms(currency="EUR"))
    assert result.settled[-1] == (10,)


def test_due_settlement_precedes_default_and_gap_cash_is_added():
    dates = (D(1), D(2), D(3))
    schedule = MarginEventSchedule(dates, (D(2),))
    csa = CsaTerms(settlement_lag_days=1, currency="EUR")
    closeout = CloseoutSchedule((D(3),), (D(3),))
    identity = scenario_identity(D(1))
    gap = gap_paths(closeout.default_dates, closeout.closeout_dates, ((5,),), identity)
    out = collateralized_closeout_paths(dates, ((0,), (100,), (110,)), schedule,
                                        closeout, csa, gap_cashflows=gap, identity=identity,
                                        netting_set="ns-test")
    assert out.frozen_collateral == ((100,),)
    assert out.raw_exposure == ((15,),)


def test_frozen_balance_accrues_to_closeout_and_gap_uses_closeout_value():
    dates = (D(1), D(2), D(3), D(4))
    schedule = MarginEventSchedule(dates, (D(2),))
    csa = CsaTerms(settlement_lag_days=1, remuneration_rate=.365, currency="EUR")
    closeout = CloseoutSchedule((D(3),), (D(4),))
    identity = scenario_identity(D(1))
    gap = gap_paths(closeout.default_dates, closeout.closeout_dates, ((5,),), identity)
    out = collateralized_closeout_paths(dates, ((0,), (100,), (110,), (120,)), schedule,
                                        closeout, csa, gap_cashflows=gap, identity=identity,
                                        netting_set="ns-test")
    accrued = 100 * (1 + .365 / 365)
    assert out.frozen_collateral[0] == pytest.approx((accrued,))
    assert out.raw_exposure[0] == pytest.approx((125 - accrued,))


def test_pathwise_index_fixings_continue_accruing_frozen_balance_to_closeout():
    dates = (D(1), D(2), D(3), D(4))
    schedule = MarginEventSchedule(dates, (D(2),))
    csa = CsaTerms(settlement_lag_days=1, currency="EUR")
    closeout = CloseoutSchedule((D(3),), (D(4),))
    identity = scenario_identity(D(1))
    rates = ((0.0,), (0.0,), (0.0,), (1.46,))
    fixings = PathwiseFixingLedger(
        index_name="EUR-EONIA", currency="EUR", index_day_counter="Actual/360",
        projection_curve_reference="Yield/EUR/EUR1D", update_dates=dates,
        fixing_dates=dates, value_dates=dates,
        maturity_dates=(D(2), D(3), D(4), D(5)), accruals=(1 / 360,) * 4,
        rates=rates, path_ids=identity.path_ids, identity=identity, source_id="d" * 64,
    )
    gap = gap_paths(closeout.default_dates, closeout.closeout_dates, ((5,),), identity)
    result = collateralized_closeout_paths(
        dates, ((0,), (100,), (100,), (120,)), schedule, closeout, csa,
        gap_cashflows=gap, identity=identity, netting_set="ns-test",
        initial_vm=100.0, remuneration_fixings=fixings,
    )
    # The default-date account was frozen at 100, then one day's closeout
    # accrual uses the pathwise fixing at the closeout date.
    frozen = 100.0 * (1.0 + 1.46 / 365.0)
    assert result.frozen_collateral[0] == pytest.approx((frozen,))
    assert result.raw_exposure[0] == pytest.approx((125.0 - frozen,))


def test_off_grid_pathwise_settlement_flips_balance_and_selects_spread_by_sign():
    dates = tuple(date(2025, 1, 1) + timedelta(days=offset) for offset in range(6))
    identity = scenario_identity(dates[0])
    ledger = PathwiseFixingLedger(
        index_name="EUR-EONIA", currency="EUR", index_day_counter="Actual/360",
        projection_curve_reference="Yield/EUR/EUR1D", update_dates=(dates[0], dates[4]),
        fixing_dates=(dates[0], dates[4]), value_dates=(dates[0], dates[4]),
        maturity_dates=(dates[1], dates[5]), accruals=(1 / 360, 1 / 360),
        rates=((0.0,), (0.365,)), path_ids=identity.path_ids,
        identity=identity, source_id="f" * 64,
    )
    terms = CsaTerms(
        settlement_lag_days=2, remuneration_spread_receive=0.01,
        remuneration_spread_pay=0.02, currency="EUR",
    )
    schedule = MarginEventSchedule(dates, (dates[1],))
    values = ((0.0,), (-50.0,), (-50.0,), (-50.0,), (-50.0,), (-50.0,))
    result = collateral_paths(
        dates, values, schedule, terms, initial_vm=50.0,
        remuneration_fixings=ledger,
    )

    receive_factor = 1.0 + (0.365 - 0.01) / 365.0
    pay_factor = 1.0 + (0.365 - 0.02) / 365.0
    due_transfer = -50.0 - 50.0 * receive_factor
    after_settlement = 50.0 * receive_factor**3 + due_transfer
    assert ledger.rates_for_event(dates[1]) == (0.365,)  # off-grid selects next source row
    assert result.settled[2][0] > 0.0
    assert result.settled[3][0] == pytest.approx(after_settlement)
    assert result.settled[3][0] < 0.0  # transfer flips received collateral to posted
    assert result.settled[5][0] == pytest.approx(after_settlement * pay_factor**2)

    # The flat-rate API remains equivalent when the fixing path is constant.
    scalar = collateral_paths(
        dates, values, schedule,
        CsaTerms(settlement_lag_days=2, remuneration_rate=0.365,
                 remuneration_spread_receive=0.01, remuneration_spread_pay=0.02,
                 currency="EUR"),
        initial_vm=50.0,
    )
    for scalar_row, pathwise_row in zip(scalar.settled, result.settled):
        assert scalar_row == pytest.approx(pathwise_row)


def test_hypothetical_defaults_preserve_earlier_survival_calls():
    dates = (D(1), D(2), D(3), D(4))
    schedule = MarginEventSchedule(dates, (D(2), D(3)))
    values = ((0,), (100,), (100,), (100,))
    csa = CsaTerms(currency="EUR")
    batched = CloseoutSchedule((D(2), D(3)), (D(2), D(3)))
    identity = scenario_identity(D(1))
    batched_gap = gap_paths(batched.default_dates, batched.closeout_dates, ((0,), (0,)), identity)
    out = collateralized_closeout_paths(dates, values, schedule, batched, csa,
                                        gap_cashflows=batched_gap, identity=identity,
                                        netting_set="ns-test")
    first_schedule = CloseoutSchedule((D(2),), (D(2),))
    first_gap = gap_paths(first_schedule.default_dates, first_schedule.closeout_dates, ((0,),), identity)
    first = collateralized_closeout_paths(
        dates, values, schedule, first_schedule, csa, gap_cashflows=first_gap, identity=identity,
        netting_set="ns-test")
    second_schedule = CloseoutSchedule((D(3),), (D(3),))
    second_gap = gap_paths(second_schedule.default_dates, second_schedule.closeout_dates, ((0,),), identity)
    second = collateralized_closeout_paths(
        dates, values, schedule, second_schedule, csa, gap_cashflows=second_gap, identity=identity,
        netting_set="ns-test")
    assert out.frozen_collateral == ((0,), (100,))
    assert out.raw_exposure == ((100,), (0,))
    assert out.frozen_collateral == first.frozen_collateral + second.frozen_collateral
    assert out.raw_exposure == first.raw_exposure + second.raw_exposure


def test_calls_after_default_are_frozen_without_future_settlement_requirements():
    dates = (D(1), D(2), D(3))
    schedule = MarginEventSchedule(dates, (D(3),))
    closeout = CloseoutSchedule((D(2),), (D(3),))
    identity = scenario_identity(D(1))
    gap = gap_paths(closeout.default_dates, closeout.closeout_dates, ((0,),), identity)
    out = collateralized_closeout_paths(
        dates, ((0,), (10,), (20,)), schedule, closeout,
        CsaTerms(settlement_lag_days=2, currency="EUR"), gap_cashflows=gap,
        identity=identity, netting_set="ns-test")
    assert out.frozen_collateral == ((0,),)
    assert out.raw_exposure == ((20,),)


@pytest.mark.parametrize("rate", [0.365, -0.365])
def test_remuneration_is_grid_refinement_invariant(rate):
    coarse_dates = (D(1), D(4))
    fine_dates = (D(1), D(2), D(4))
    coarse = collateral_paths(coarse_dates, ((0,), (0,)), MarginEventSchedule(coarse_dates, ()),
                              CsaTerms(remuneration_rate=rate, currency="EUR"), initial_vm=100)
    fine = collateral_paths(fine_dates, ((0,), (0,), (0,)), MarginEventSchedule(fine_dates, ()),
                            CsaTerms(remuneration_rate=rate, currency="EUR"), initial_vm=100)
    expected = 100 * (1 + rate / 365) ** 3
    assert math.isclose(coarse.settled[-1][0], expected, rel_tol=1e-12, abs_tol=1e-10)
    assert math.isclose(fine.settled[-1][0], expected, rel_tol=1e-12, abs_tol=1e-10)


def test_remuneration_matches_pinned_ore_daily_compounding():
    terms = CsaTerms(remuneration_rate=.05, currency="EUR")
    dates = (D(1), D(4))
    result = collateral_paths(
        dates, ((0,), (0,)), MarginEventSchedule(dates, ()), terms, initial_vm=100,
    )
    assert result.settled[-1] == pytest.approx((100 * (1 + .05 / 365) ** 3,))


def test_remuneration_requires_positive_daily_factor():
    with pytest.raises(ValueError, match="greater than -365"):
        CsaTerms(remuneration_rate=-365, currency="EUR")


def test_rejects_missing_exact_settlement_and_closeout_dates():
    dates = (D(1), D(2), D(4))
    schedule = MarginEventSchedule(dates, (D(2),))
    with pytest.raises(ValueError, match="settlement date"):
        collateral_paths(dates, ((0,), (1,), (1,)), schedule,
                         CsaTerms(settlement_lag_days=1, minimum_transfer_amount=0, currency="EUR"))
    bad = CloseoutSchedule((D(2),), (D(3),))
    identity = scenario_identity(D(1))
    gap = gap_paths(bad.default_dates, bad.closeout_dates, ((0,),), identity)
    with pytest.raises(ValueError, match="exact value grid"):
        collateralized_closeout_paths(dates, ((0,), (1,), (1,)), schedule, bad, CsaTerms(currency="EUR"),
                                      gap_cashflows=gap, identity=identity, netting_set="ns-test")
