"""Discrete settled/pending variation margin ledger for raw same-currency marks."""
from __future__ import annotations

from datetime import date, timedelta
import math
from .types import CsaTerms, MarginEventSchedule, CollateralStatePaths, _matrix


def target_collateral(value: float, terms: CsaTerms) -> float:
    """Signed target balance: received is positive and posted is negative.

    Separate received and posted thresholds leave a no-transfer band around
    zero. The configured symmetric MTA is applied to the residual transfer,
    not to the target itself.
    """
    return max(value - terms.threshold_received, 0.0) - max(-value - terms.threshold_posted, 0.0)


def remuneration_factor(rate: float, days: int) -> float:
    """Accrue an annualized collateral index rate with daily compounding.

    Pinned ORE's CollateralAccount uses ``(1 + rate / 365) ** days``. The
    cumulative factor composes consistently when an interval is split by
    extra observation dates.
    """
    return (1.0 + rate / 365.0) ** days


def collateral_paths(dates, values, schedule: MarginEventSchedule, terms: CsaTerms,
                     *, frozen_dates=(), cancel_pending_dates=(), stop_after=None,
                     initial_vm: float = 0.0) -> CollateralStatePaths:
    """Run cash VM on raw ``[date,path]`` values and an exact event grid.

    Due transfers settle before a call. The requested transfer is target minus
    settled balance and all pending transfers; MTA is symmetric. A delayed
    settlement must be present as an exact grid date. The first date is only
    the opening balance (default zero) and does not trigger a call.
    """
    result, _ = _collateral_paths_with_snapshots(
        dates, values, schedule, terms, frozen_dates=frozen_dates,
        cancel_pending_dates=cancel_pending_dates, stop_after=stop_after,
        initial_vm=initial_vm,
    )
    return result


def _collateral_paths_with_snapshots(
    dates, values, schedule: MarginEventSchedule, terms: CsaTerms, *,
    snapshot_dates=(), frozen_dates=(), cancel_pending_dates=(), stop_after=None,
    initial_vm: float = 0.0,
) -> tuple[CollateralStatePaths, dict[date, tuple[float, ...]]]:
    """Run the ledger once and optionally retain settled balances before calls.

    A snapshot at a call date reflects remuneration and due settlements on the
    date, before that date's margin call. This is the collateral balance for an
    alternative default at that date: the default-date call is suppressed and
    pending transfers are cancelled after due settlements.
    """
    dates = tuple(dates)
    if dates != schedule.dates:
        raise ValueError("value and margin schedule dates must match exactly; interpolation is unsupported")
    values = tuple(tuple(row) for row in values)
    vals = _matrix(values, len(dates), len(values[0]) if values else 0, "values")
    if terms.minimum_transfer_amount < 0:
        raise ValueError("minimum transfer amount must be non-negative")
    index = {d: i for i, d in enumerate(dates)}
    snapshot_dates = set(snapshot_dates)
    if not snapshot_dates.issubset(index):
        raise ValueError("collateral snapshot dates must lie on the exact value grid")
    calls = set(schedule.call_dates)
    frozen_dates = set(frozen_dates)
    cancel_pending_dates = set(cancel_pending_dates)
    paths = len(vals[0])
    initial_vm = float(initial_vm)
    if not math.isfinite(initial_vm):
        raise ValueError("initial_vm must be finite")
    settled = [initial_vm] * paths
    pending = []  # (due date, per-path signed amount)
    prev = dates[0]
    s_rows, p_rows, t_rows = [], [], []
    snapshots: dict[date, tuple[float, ...]] = {}
    for i, day in enumerate(dates):
        target = [target_collateral(vals[i][p], terms) for p in range(paths)]
        if stop_after is not None and day > stop_after:
            s_rows.append(tuple(settled))
            p_rows.append(tuple(0.0 for _ in range(paths)))
            t_rows.append(tuple(target))
            continue
        factor = remuneration_factor(terms.remuneration_rate, (day - prev).days)
        settled = [x * factor for x in settled]
        due = [transfer for due_date, transfer in pending if due_date == day]
        if due:
            for transfer in due:
                settled = [x + y for x, y in zip(settled, transfer)]
            pending = [(d, a) for d, a in pending if d != day]
        if day in snapshot_dates:
            snapshots[day] = tuple(settled)
        if day in calls and day not in frozen_dates:
            current_pending = [sum(amount[p] for _, amount in pending) for p in range(paths)]
            transfers = [target[p] - settled[p] - current_pending[p] for p in range(paths)]
            transfers = [x if abs(x) >= terms.minimum_transfer_amount and x != 0 else 0.0 for x in transfers]
            if any(transfers):
                due_day = day + timedelta(days=terms.settlement_lag_days)
                if due_day not in index:
                    raise ValueError(f"settlement date {due_day} is missing from the exact value grid")
                if due_day == day:
                    settled = [x + y for x, y in zip(settled, transfers)]
                else:
                    pending.append((due_day, transfers))
        if day in cancel_pending_dates:
            pending.clear()
        s_rows.append(tuple(settled))
        p_rows.append(tuple(sum(amount[p] for _, amount in pending) for p in range(paths)))
        t_rows.append(tuple(target))
        prev = day
    result = CollateralStatePaths(dates, tuple(s_rows), tuple(p_rows), tuple(t_rows), terms.currency)
    return result, snapshots
