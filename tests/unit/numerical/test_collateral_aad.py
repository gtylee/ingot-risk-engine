from datetime import date, timedelta

import numpy as np
import pytest

from ingot.aad_collateral import (
    build_frozen_collateral_tape,
    build_frozen_mpor_tape,
    replay_frozen_collateral,
    replay_frozen_mpor,
)
from ingot.collateral.margin import collateral_paths
from ingot.collateral.closeout_types import CloseoutSchedule
from ingot.collateral.margin_types import CsaTerms, MarginEventSchedule
from ingot.numerical.backend import NumericalBackend


def ledger(values, *, threshold=1.0, mta=0.25, lag=1):
    dates = tuple(date(2024, 1, 1) + timedelta(days=i) for i in range(len(values)))
    schedule = MarginEventSchedule(dates, dates[1:-1:2])
    terms = CsaTerms(threshold_received=threshold, threshold_posted=threshold,
                     minimum_transfer_amount=mta, settlement_lag_days=lag,
                     remuneration_rate=.036, currency="USD")
    return dates, schedule, terms


def test_frozen_torch_replay_matches_discrete_ledger_and_gradients():
    torch = pytest.importorskip("torch")
    values = np.array([[0.0, 0.0], [2.0, -2.0], [2.2, -1.7], [1.8, -1.2],
                       [1.6, -.9]], dtype=np.float64)
    dates, schedule, terms = ledger(values)
    expected = collateral_paths(dates, values, schedule, terms)
    tape = build_frozen_collateral_tape(dates, values, schedule, terms)
    x = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    actual = replay_frozen_collateral(x, tape)
    np.testing.assert_allclose(actual.settled.detach().numpy(), expected.settled)
    np.testing.assert_allclose(actual.pending.detach().numpy(), expected.pending)
    np.testing.assert_allclose(actual.target.detach().numpy(), expected.target)
    grad = torch.autograd.grad(actual.settled[-1].sum(), x)[0]
    # In a stable branch each live transfer carries a +1 mark derivative;
    # pending settlement must not change it, while later remuneration accrues.
    # The transfer settles at date two, so the date-two factor accrues before
    # it enters the balance; only subsequent rows affect this derivative.
    accrued = np.prod([row[0] for row in tape.remuneration_factors[3:]])
    assert grad[1, 0].item() == pytest.approx(accrued)
    # The posted path is then partially replaced by the next call.  Its
    # derivative is the small residual from the two remuneration periods,
    # rather than a second independent +1 transfer.
    posted_residual = tape.remuneration_factors[3][1] * (
        tape.remuneration_factors[4][1] - 1.0
    )
    assert grad[1, 1].item() == pytest.approx(posted_residual)
    assert grad[0].abs().sum().item() == 0.0


def test_frozen_tape_supports_numpy_replay_without_torch():
    values = np.array([[0.0], [2.0], [2.2], [1.8], [1.6]], dtype=np.float64)
    dates, schedule, terms = ledger(values)
    tape = build_frozen_collateral_tape(dates, values, schedule, terms)
    actual = replay_frozen_collateral(values, tape, backend=NumericalBackend.numpy())
    expected = collateral_paths(dates, values, schedule, terms)
    np.testing.assert_allclose(actual.settled, expected.settled)
    np.testing.assert_allclose(actual.pending, expected.pending)


def test_exact_threshold_and_mta_kinks_fail_closed():
    values = np.array([[0.0], [1.0], [1.8], [1.6], [1.5]], dtype=np.float64)
    dates, schedule, terms = ledger(values)
    with pytest.raises(ValueError, match="threshold kink"):
        build_frozen_collateral_tape(dates, values, schedule, terms)
    values[1, 0] = 1.5
    # The first transfer settles on day two.  On the next call the residual
    # is exactly one MTA away from the settled balance.
    values[3, 0] = 1.25
    terms = CsaTerms(threshold_received=1.0, threshold_posted=1.0,
                     minimum_transfer_amount=.25, settlement_lag_days=1,
                     remuneration_rate=0.0, currency="USD")
    with pytest.raises(ValueError, match="MTA kink"):
        build_frozen_collateral_tape(dates, values, schedule, terms)


def test_frozen_tape_does_not_claim_exercise_or_policy_derivatives():
    values = np.array([[0.0], [2.0], [2.2], [1.8], [1.6]], dtype=np.float64)
    dates, schedule, terms = ledger(values)
    tape = build_frozen_collateral_tape(dates, values, schedule, terms)
    assert tape.terms.settlement_lag_days == 1
    assert tape.frozen_indices == ()


def test_frozen_mpor_snapshot_matches_ledger_and_replays_gap_graph():
    torch = pytest.importorskip("torch")
    values = np.array([[0.0], [2.0], [2.2], [1.8], [1.6]], dtype=np.float64)
    dates, schedule, terms = ledger(values)
    closeout = CloseoutSchedule((dates[2],), (dates[4],))
    tape = build_frozen_mpor_tape(dates, values, schedule, closeout, terms)
    x = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    gap = torch.tensor([[0.125]], dtype=torch.float64, requires_grad=True)
    actual = replay_frozen_mpor(x, tape, gap_cashflows=gap)
    # The first transfer settles on the default date; the default-date call
    # is suppressed, and the settled balance then accrues through closeout.
    factor = np.prod([row[0] for row in tape.accrual_factors])
    expected_collateral = factor
    assert actual.frozen_collateral[0, 0].item() == pytest.approx(expected_collateral)
    assert actual.raw_exposure[0, 0].item() == pytest.approx(1.6 - expected_collateral + .125)
    dx, dgap = torch.autograd.grad(actual.raw_exposure.sum(), (x, gap))
    assert dx[4, 0].item() == pytest.approx(1.0)
    assert dgap[0, 0].item() == pytest.approx(1.0)


def test_irregular_grid_settles_by_calendar_date_not_row_offset():
    dates = tuple(date(2024, 1, day) for day in (1, 2, 4, 5))
    values = np.array([[0., 0.], [2., -3.], [2.2, -2.7], [2.4, -2.6]])
    schedule = MarginEventSchedule(dates, (dates[1],))
    terms = CsaTerms(currency="USD", settlement_lag_days=2,
                     threshold_received=1., threshold_posted=1., minimum_transfer_amount=.25)
    tape = build_frozen_collateral_tape(dates, values, schedule, terms)
    assert tape.transfer_due_indices[1] == 2
    actual = replay_frozen_collateral(values, tape, backend=NumericalBackend.numpy())
    np.testing.assert_array_equal(actual.settled, ((0., 0.), (0., 0.), (1., -2.), (1., -2.)))


def test_default_cancels_pending_transfers_and_does_not_process_later_calls():
    dates = tuple(date(2024, 1, i) for i in range(1, 6))
    values = np.array([[0.], [2.], [2.2], [2.4], [3.]])
    schedule = MarginEventSchedule(dates, (dates[1], dates[4]))
    closeout = CloseoutSchedule((dates[2],), (dates[4],))
    terms = CsaTerms(currency="USD", settlement_lag_days=2,
                     threshold_received=1., threshold_posted=1., minimum_transfer_amount=.25)
    tape = build_frozen_mpor_tape(dates, values, schedule, closeout, terms)
    result = replay_frozen_mpor(values, tape, backend=NumericalBackend.numpy())
    assert result.frozen_collateral.item() == 0.0
    assert result.raw_exposure.item() == 3.0


def test_zero_threshold_and_mta_are_linear_but_live_asymmetric_remuneration_is_not():
    torch = pytest.importorskip("torch")
    dates = tuple(date(2024, 1, i) for i in range(1, 5))
    values = np.array([[0.], [0.], [1.], [2.]])
    schedule = MarginEventSchedule(dates, (dates[1],))
    terms = CsaTerms(currency="USD")
    tape = build_frozen_collateral_tape(dates, values, schedule, terms)
    x = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    output = replay_frozen_collateral(x, tape)
    grad, = torch.autograd.grad(output.settled[-1].sum(), x)
    assert grad[1].item() == 1.0
    asymmetric = CsaTerms(currency="USD", remuneration_spread_pay=.01)
    with pytest.raises(ValueError, match="remuneration sign kink"):
        build_frozen_collateral_tape(dates, values, schedule, asymmetric)
