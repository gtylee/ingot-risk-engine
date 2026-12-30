"""Account replay in pinned ORE CollateralExposureHelper coordinates."""
from __future__ import annotations

import numpy as np

from ingot.collateral.ore_request_types import NettingSetTerms, _period_days
from ingot.errors import UnsupportedInputError

STORED_DEFAULT_MODES = frozenset(("Symmetric", "AsymmetricCVA", "AsymmetricDVA"))
MARGIN_REPLAY_MODES = STORED_DEFAULT_MODES | {"NoLag"}


def _margin(terms, mark, vm, pending):
    value = mark + terms.independent_amount_held
    target = np.maximum(value - terms.threshold_receive, 0.) + np.minimum(value + terms.threshold_pay, 0.)
    transfer = target - vm - pending
    mta = np.where(transfer >= 0., terms.minimum_transfer_amount_receive, terms.minimum_transfer_amount_pay)
    return np.where(np.abs(transfer) >= mta, transfer, 0.)


def replay_margin_account(
    terms: NettingSetTerms, marks, fx, rates, days, end_offset: int, *, calculation_type: str,
    opening_vm: float = 0.,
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
    # ORE initializes the projected account with the first delivery amount.
    # The actual opening balance remains separate for the as-of exposure.
    vm = _margin(terms, marks[0], opening_vm, 0.)
    pending = np.zeros(paths)
    updated = np.zeros(paths, dtype=int)
    all_paths = np.ones(paths, dtype=bool)
    queue: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    # Project each observation to its first history entry at or after that
    # date. Partial payment masks can resolve paths on different dates.
    # Draining all due payments before each event makes history dates
    # nondecreasing. Hold one timestamp until no later payment can rewrite
    # it, notably the deferred zero-lag call at the next event.
    settled = np.zeros_like(marks)
    next_obs = np.zeros(paths, dtype=np.intp)
    first = 0
    pending_offset = None
    history_values = np.empty(paths)
    history_present = np.empty(paths, dtype=bool)

    def project():
        nonlocal first
        stop = int(np.searchsorted(days, pending_offset, side="right"))
        for obs in range(first, stop):
            take = history_present & (next_obs <= obs)
            settled[obs, take] = history_values[take] * fx[obs, take]
        next_obs[history_present] = stop
        first = int(next_obs.min())

    def record(offset, mask):
        nonlocal pending_offset
        if pending_offset is not None and pending_offset != offset:
            project()
            pending_offset = None
        # Most daily events precede the next monthly observation. They
        # still accrue and settle VM, but require no history allocation.
        if first == len(days) or days[first] > offset:
            return
        if pending_offset is None:
            pending_offset = offset
            history_present.fill(False)
        history_values[mask] = vm[mask]
        history_present[mask] = True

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
    if pending_offset is not None:
        project()
    # Observations strictly after close have no later history entry.
    history_values.fill(0.)
    for obs in range(first, len(days)):
        settled[obs] = history_values * fx[obs]
    return settled
