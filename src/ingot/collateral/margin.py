"""Discrete settled/pending variation margin ledger for raw same-currency marks."""
from __future__ import annotations

from datetime import date, timedelta
import math
from .types import CsaTerms, MarginEventSchedule, CollateralStatePaths, _matrix


def target_collateral(value: float, terms: CsaTerms) -> float:
    """Signed CSA target: received positive, posted negative."""
    return max(value - terms.threshold_received, 0.0) - max(-value - terms.threshold_posted, 0.0)


def collateral_paths(dates, values, schedule: MarginEventSchedule, terms: CsaTerms,
                     *, frozen_dates=(), initial_vm: float = 0.0) -> CollateralStatePaths:
    """Run margin calls on a [date, path] value grid; dates are exact event dates."""
    dates = tuple(dates)
    if dates != schedule.dates:
        raise ValueError("value and margin schedule dates must match exactly; interpolation is unsupported")
    values = tuple(tuple(row) for row in values)
    vals = _matrix(values, len(dates), len(values[0]) if values else 0, "values")
    if terms.minimum_transfer_amount < 0:
        raise ValueError("minimum transfer amount must be non-negative")
    index = {d: i for i, d in enumerate(dates)}
    calls = set(schedule.call_dates)
    paths = len(vals[0])
    initial_vm = float(initial_vm)
    if not math.isfinite(initial_vm):
        raise ValueError("initial_vm must be finite")
    settled = [initial_vm] * paths
    pending = []  # (due date, per-path signed amount)
    prev = dates[0]
    s_rows, p_rows, t_rows = [], [], []
    for i, day in enumerate(dates):
        year_factor = (day - prev).days / 365.0
        settled = [x * (1 + terms.remuneration_rate * year_factor) for x in settled]
        due = [transfer for due_date, transfer in pending if due_date == day]
        if due:
            for transfer in due:
                settled = [x + y for x, y in zip(settled, transfer)]
            pending = [(d, a) for d, a in pending if d != day]
        target = [target_collateral(vals[i][p], terms) for p in range(paths)]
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
        s_rows.append(tuple(settled))
        p_rows.append(tuple(sum(amount[p] for _, amount in pending) for p in range(paths)))
        t_rows.append(tuple(target))
        prev = day
    return CollateralStatePaths(dates, tuple(s_rows), tuple(p_rows), tuple(t_rows), terms.currency)
