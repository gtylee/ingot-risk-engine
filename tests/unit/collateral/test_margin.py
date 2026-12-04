from datetime import date

import pytest

from ingot.collateral import (CsaTerms, MarginEventSchedule, CloseoutSchedule,
                             target_collateral, collateral_paths, collateralized_closeout_paths)

D = lambda n: date(2025, 1, n)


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
    assert result.settled[3] == pytest.approx((-99.9,))


def test_no_initial_call_and_default_cancels_pending_and_freezes_balance():
    dates = (D(1), D(2), D(3), D(4))
    schedule = MarginEventSchedule(dates, (D(2), D(3)))
    csa = CsaTerms(settlement_lag_days=2, remuneration_rate=.365, currency="EUR")
    closeout = CloseoutSchedule((D(3),), (D(4),), ((7,),))
    out = collateralized_closeout_paths(dates, ((50,), (100,), (200,), (210,)), schedule, closeout, csa)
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
    closeout = CloseoutSchedule((D(3),), (D(3),), ((5,),))
    out = collateralized_closeout_paths(dates, ((0,), (100,), (110,)), schedule, closeout, csa)
    assert out.frozen_collateral == ((100,),)
    assert out.raw_exposure == ((15,),)


def test_frozen_balance_accrues_to_closeout_and_gap_uses_closeout_value():
    dates = (D(1), D(2), D(3), D(4))
    schedule = MarginEventSchedule(dates, (D(2),))
    csa = CsaTerms(settlement_lag_days=1, remuneration_rate=.365, currency="EUR")
    closeout = CloseoutSchedule((D(3),), (D(4),), ((5,),))
    out = collateralized_closeout_paths(dates, ((0,), (100,), (110,), (120,)), schedule, closeout, csa)
    assert out.frozen_collateral[0] == pytest.approx((100.1,))
    assert out.raw_exposure[0] == pytest.approx((24.9,))


def test_rejects_missing_exact_settlement_and_closeout_dates():
    dates = (D(1), D(2), D(4))
    schedule = MarginEventSchedule(dates, (D(2),))
    with pytest.raises(ValueError, match="settlement date"):
        collateral_paths(dates, ((0,), (1,), (1,)), schedule,
                         CsaTerms(settlement_lag_days=1, minimum_transfer_amount=0, currency="EUR"))
    bad = CloseoutSchedule((D(2),), (D(3),), ((0,),))
    with pytest.raises(ValueError, match="exact value grid"):
        collateralized_closeout_paths(dates, ((0,), (1,), (1,)), schedule, bad, CsaTerms(currency="EUR"))
