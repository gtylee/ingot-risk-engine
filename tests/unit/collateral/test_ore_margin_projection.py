"""Bitwise equivalence against the former daily-history ledger at 7753dd79."""
from dataclasses import replace

import numpy as np
import pytest

from ingot.collateral.ore_margin_account import MARGIN_REPLAY_MODES, _margin, replay_margin_account
from ingot.collateral.ore_request_types import NettingSetTerms, _period_days
from ingot.errors import UnsupportedInputError


# Frozen test-only reference. Its historical reverse projection is independent
# of the new chronological projection; margin and accrual arithmetic are
# intentionally unchanged. Keep it even when the production path evolves.
def _previous_daily_history(
    terms: NettingSetTerms, marks, fx, rates, days, end_offset: int, *, calculation_type: str,
):
    """Replay separate call/post calendars; sample native lower-bound history.

    Between grid observations ORE uses the next available mark, FX and fixing.
    Due payments accrue to their own date at the current event fixing, including
    when call and post schedules differ. An immediate call is entered AFTER
    account update, so it first appears when a subsequent event processes it.
    """
    if calculation_type not in MARGIN_REPLAY_MODES:
        raise UnsupportedInputError("unsupported stored-default-cube calculation type")
    paths = marks.shape[1]
    lag = 0 if calculation_type == "NoLag" else terms.margin_period_days
    call = _period_days(terms.call_frequency, "call frequency")
    post = _period_days(terms.post_frequency, "post frequency")
    events = sorted(set(range(0, end_offset + 1, call)) | set(range(0, end_offset + 1, post)))
    vm = _margin(terms, marks[0], 0., 0.)
    pending = np.zeros(paths)
    updated = np.zeros(paths, dtype=int)
    all_paths = np.ones(paths, dtype=bool)
    queue: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    history: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def record(offset, mask):
        if offset not in history:
            history[offset] = (np.zeros(paths), np.zeros(paths, dtype=bool))
        values, present = history[offset]
        values[mask] = vm[mask]
        present[mask] = True

    def accrue(offset, mask, rate):
        factor = 1. + (rate - np.where(vm >= 0., terms.remuneration_spread_receive,
                                        terms.remuneration_spread_pay)) / 365.
        if np.any(factor[mask] <= 0.):
            raise UnsupportedInputError("source collateral daily accrual factor is not positive")
        vm[mask] *= np.power(factor[mask], offset - updated[mask])
        updated[mask] = offset

    for offset in events:
        row = min(int(np.searchsorted(days, offset, side="left")), len(days) - 1)
        for pay in sorted(due for due in queue if due <= offset):
            amount, mask = queue.pop(pay)
            accrue(pay, mask, rates[row])
            vm += amount
            pending -= amount
            record(pay, mask)
        accrue(offset, all_paths, rates[row])
        record(offset, all_paths)
        transfer = _margin(terms, marks[row] / fx[row], vm, pending)
        for positive, frequency, immediate_mode in (
            (True, call, "AsymmetricDVA"), (False, post, "AsymmetricCVA"),
        ):
            if offset % frequency:
                continue
            amount = np.where(transfer > 0. if positive else transfer < 0., transfer, 0.)
            if not np.any(amount):
                continue
            pay = offset if calculation_type in {"NoLag", immediate_mode} else offset + lag
            # Native updateMarginCall only queues the transfer, even with
            # zero lag. The next event processes it on its original pay date
            # and updates that history row. If this is the final event the
            # transfer instead remains pending and closeAccount discards it.
            amounts, present = queue.get(pay, (np.zeros(paths), np.zeros(paths, dtype=bool)))
            amounts += amount
            present |= amount != 0.
            queue[pay] = (amounts, present)
            pending += amount

    # Native closeAccount writes zero on the day after the account ends.
    vm[:] = 0.
    record(end_offset + 1, all_paths)
    # Lower-bound lookup can differ across paths: a path with no transfer on a
    # given date has no account history entry on that date.
    settled = np.zeros_like(marks)
    next_values = np.zeros(paths)
    obs = len(days) - 1
    for offset in sorted(history, reverse=True):
        while obs >= 0 and days[obs] > offset:
            settled[obs] = next_values * fx[obs]
            obs -= 1
        values, present = history[offset]
        next_values[present] = values[present]
    while obs >= 0:
        settled[obs] = next_values * fx[obs]
        obs -= 1
    return settled


@pytest.mark.parametrize("mode", sorted(MARGIN_REPLAY_MODES))
@pytest.mark.parametrize(("call", "post", "lag"), [
    ("1D", "1D", 0), ("1D", "1D", 14), ("1W", "2W", 21),
    ("2W", "1W", 7), ("3D", "5D", 2), ("2W", "2W", 14),
])
@pytest.mark.parametrize("seed", [3, 8, 42, 119])
def test_observation_projection_matches_daily_history_bits(mode, call, post, lag, seed):
    rng = np.random.default_rng(seed)
    end = 72 + seed % 14
    paths = 17
    # Include off-event observations, the final deferred pay date, closure
    # and a post-closure tail. Unequal calendars create partial payment
    # records; randomized MTA and directional marks create distinct masks.
    days = np.unique(np.r_[0, rng.choice(end, size=26, replace=False),
                           end - 1, end, end + 1, end + 7])
    shape = (len(days), paths)
    marks = (rng.integers(-30, 31, size=shape[::-1]).T * 15_000.).astype(float)
    marks[0] = 60_000.
    fx = np.exp(rng.normal(0., .15, size=shape))
    rates = rng.normal(.01, .025, size=shape)
    terms = NettingSetTerms("independent-A", "USD", "USD-FedFunds",
                           100_000., 250_000., 15_000., 30_000., -20_000., "FIXED",
                           call, post, f"{lag}D", lag, .002, -.001, ("USD",))
    # Two legal agreements may share the path grid, but neither projection
    # may depend on the other's account. Include a whole different mark
    # sign, thresholds and IA on exactly the same paths.
    cases = ((terms, marks), (replace(terms, netting_set_id="independent-B",
                                    threshold_pay=0., independent_amount_held=50_000.), -marks))
    for agreement, values in cases:
        expected = _previous_daily_history(
            agreement, values, fx, rates, days, end, calculation_type=mode)
        actual = replay_margin_account(
            agreement, values, fx, rates, days, end, calculation_type=mode)
        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
        assert not np.any(actual[days >= end + 1])


def test_observations_before_next_full_event_can_resolve_different_paths():
    # The day-5 call pays at day 8, between day-7 and day-10 margin events.
    # Path 0 has a payment on day 8; path 1 is below MTA and has its first
    # history entry on day 10. Nonzero interest distinguishes their dates.
    terms = NettingSetTerms("A", "EUR", "EUR-EONIA", 0., 0., 3., 3., 0., "FIXED",
                           "5D", "7D", "3D", 3, 0., 0., ("EUR",))
    days = np.array([0, 5, 7, 8, 9, 10, 14, 16])
    marks = np.array([[100., 100., 100.], [150., 102., 100.], [150., 102., -20.],
                      [150., 102., -20.], [150., 102., -20.], [150., 102., -20.],
                      [100., 100., 100.], [0., 0., 0.]])
    rates = np.full_like(marks, .365)
    fx = np.ones_like(marks)
    for mode in sorted(MARGIN_REPLAY_MODES):
        expected = _previous_daily_history(terms, marks, fx, rates, days, 14,
                                           calculation_type=mode)
        actual = replay_margin_account(terms, marks, fx, rates, days, 14,
                                        calculation_type=mode)
        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
        if mode == "Symmetric":
            assert actual[3, 0] != actual[5, 0]
            assert actual[3, 1] == actual[5, 1]


def test_immediate_final_deferred_transfer_and_zero_close_preserve_bits():
    terms = NettingSetTerms("A", "EUR", "EUR-EONIA", 0., 0., 0., 0., 0., "FIXED",
                           "1W", "1W", "1W", 7, 0., 0., ("EUR",))
    days = np.array([0, 1, 6, 7, 8, 13, 14, 15, 16])
    marks = np.array([[100., 100.], [200., -200.], [200., -200.],
                      [200., -200.], [0., 0.], [0., 0.], [0., 0.], [0., 0.], [0., 0.]])
    fx = np.ones_like(marks)
    rates = np.zeros_like(marks)
    expected = _previous_daily_history(terms, marks, fx, rates, days, 14,
                                       calculation_type="NoLag")
    actual = replay_margin_account(terms, marks, fx, rates, days, 14,
                                    calculation_type="NoLag")
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
    np.testing.assert_array_equal(actual[6:], [[200., -200.], [0., 0.], [0., 0.]])
