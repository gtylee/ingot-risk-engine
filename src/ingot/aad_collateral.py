"""Opt-in first-order replay of a settled cash-VM ledger.

The ledger's economic decisions (whether a call is made, and whether a
transfer settles) are discrete.  This module deliberately freezes those
decisions from a reference run and differentiates only the arithmetic on the
selected branches.  It is therefore useful for stable-branch risk, but is
not a claim that an MTA, threshold, default or exercise decision is smooth.
At an exact kink the tape refuses to build; callers should use directional
bumps or a policy-aware method instead.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import math
from typing import Sequence

import numpy as np

from ingot.collateral.margin import _remuneration_factors, collateral_paths
from ingot.collateral.closeout_types import CloseoutSchedule
from ingot.collateral.margin_types import CsaTerms, MarginEventSchedule
from ingot.collateral.remuneration import PathwiseFixingLedger
from ingot.numerical.backend import NumericalBackend


@dataclass(frozen=True, slots=True)
class FrozenCollateralTape:
    """Discrete choices and constants captured from one collateral run.

    ``target_modes`` uses ``1`` for received, ``-1`` for posted and ``0`` for
    no target.  ``transfer_active`` records the MTA decision at each date.
    Remuneration factors are constants because changing an index fixing or a
    receive/pay branch is a separate risk problem.  The tape carries no
    currency default: it is bound to the supplied CSA terms.
    """

    dates: tuple[date, ...]
    call_indices: tuple[int, ...]
    frozen_indices: tuple[int, ...]
    cancel_pending_indices: tuple[int, ...]
    target_modes: tuple[tuple[int, ...], ...]
    transfer_active: tuple[tuple[bool, ...], ...]
    transfer_due_indices: tuple[int, ...]
    remuneration_factors: tuple[tuple[float, ...], ...]
    initial_vm: float
    terms: CsaTerms
    path_count: int
    stop_index: int

    def __post_init__(self) -> None:
        dates = tuple(self.dates)
        if not dates or any(type(x) is not date for x in dates) or tuple(sorted(dates)) != dates:
            raise ValueError("collateral tape dates must be ordered dates")
        n, paths = len(dates), self.path_count
        if type(self.stop_index) is not int or not 0 <= self.stop_index < n:
            raise ValueError("collateral tape stop must be on the value grid")
        if type(paths) is not int or paths <= 0:
            raise ValueError("collateral tape requires a positive path count")
        if len(self.target_modes) != n or len(self.transfer_active) != n:
            raise ValueError("collateral tape date axes are inconsistent")
        if any(len(row) != paths for row in self.target_modes + self.transfer_active):
            raise ValueError("collateral tape path axes are inconsistent")
        if len(self.remuneration_factors) != n:
            raise ValueError("collateral tape remuneration axis is inconsistent")
        if any(len(row) != paths for row in self.remuneration_factors):
            raise ValueError("collateral tape remuneration path axis is inconsistent")
        if len(self.transfer_due_indices) != n:
            raise ValueError("collateral tape transfer axis is inconsistent")
        if any(mode not in (-1, 0, 1) for row in self.target_modes for mode in row):
            raise ValueError("collateral tape target mode is invalid")
        if any(not math.isfinite(value) or value <= 0
               for row in self.remuneration_factors for value in row):
            raise ValueError("collateral tape factors must be positive and finite")


@dataclass(frozen=True, slots=True)
class CollateralAdjointPaths:
    """Graph-bearing settled, pending and target paths from a frozen tape."""

    settled: object
    pending: object
    target: object
    backend: object


@dataclass(frozen=True, slots=True)
class FrozenMporTape:
    """Alternative default snapshots following the native closeout convention."""

    dates: tuple[date, ...]
    default_indices: tuple[int, ...]
    closeout_indices: tuple[int, ...]
    collateral_tapes: tuple[FrozenCollateralTape, ...]
    accrual_factors: tuple[tuple[float, ...], ...]
    path_count: int

    def __post_init__(self) -> None:
        events = len(self.default_indices)
        if not events or len(self.closeout_indices) != events:
            raise ValueError("MPOR tape requires matching default and closeout events")
        if (len(self.collateral_tapes) != events
                or len(self.accrual_factors) != events):
            raise ValueError("MPOR tape event axes are inconsistent")
        if type(self.path_count) is not int or self.path_count <= 0:
            raise ValueError("MPOR tape requires a positive path count")
        n = len(self.dates)
        if any(type(i) is not int or not 0 <= i < n for i in self.default_indices + self.closeout_indices):
            raise ValueError("MPOR tape date indices are outside the value grid")
        if any(d > c for d, c in zip(self.default_indices, self.closeout_indices)):
            raise ValueError("MPOR closeout cannot precede default")
        if any(tape.path_count != self.path_count for tape in self.collateral_tapes):
            raise ValueError("MPOR collateral tapes have inconsistent path counts")
        if any(len(row) != self.path_count for row in self.accrual_factors):
            raise ValueError("MPOR accrual factors have inconsistent path axes")
        if any(not math.isfinite(x) or x <= 0
               for row in self.accrual_factors for x in row):
            raise ValueError("MPOR accrual factors must be positive and finite")


@dataclass(frozen=True, slots=True)
class MporAdjointPaths:
    """Graph-bearing raw closeout exposure and frozen collateral paths."""

    raw_exposure: object
    frozen_collateral: object
    backend: object


def _matrix(values: Sequence[Sequence[float]], dates: tuple[date, ...]) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != len(dates) or matrix.shape[1] == 0:
        raise ValueError("collateral values must be a non-empty [date,path] matrix")
    if not np.isfinite(matrix).all():
        raise ValueError("collateral values must be finite")
    return matrix


def build_frozen_collateral_tape(
    dates: Sequence[date], values: Sequence[Sequence[float]],
    schedule: MarginEventSchedule, terms: CsaTerms, *,
    frozen_dates: Sequence[date] = (), cancel_pending_dates: Sequence[date] = (),
    initial_vm: float = 0.0,
    remuneration_fixings: PathwiseFixingLedger | None = None,
    stop_after: date | None = None,
) -> FrozenCollateralTape:
    """Capture ledger branches and constants for stable-branch differentiation.

    The reference run is validated by the ordinary ledger first.  Exact
    threshold or MTA ties are rejected because their derivative is not unique.
    This function does not differentiate CSA terms, fixing rates, default
    dates, exercise policy or collateral FX conversion.
    """
    dates = tuple(dates)
    if dates != schedule.dates:
        raise ValueError("value and margin schedule dates must match exactly")
    matrix = _matrix(values, dates)
    paths = matrix.shape[1]
    if not math.isfinite(float(initial_vm)):
        raise ValueError("initial_vm must be finite")
    # Validate settlement dates and all existing source contracts up front.
    native = collateral_paths(dates, matrix, schedule, terms,
                      frozen_dates=frozen_dates,
                      cancel_pending_dates=cancel_pending_dates,
                      stop_after=stop_after,
                      initial_vm=initial_vm,
                      remuneration_fixings=remuneration_fixings)
    index = {day: i for i, day in enumerate(dates)}
    if any(day not in index for day in (*frozen_dates, *cancel_pending_dates)):
        raise ValueError("frozen and cancelled dates must lie on the value grid")
    if stop_after is not None and stop_after not in index:
        raise ValueError("stop date must lie on the value grid")
    stop = len(dates)-1 if stop_after is None else index[stop_after]
    frozen = {index[day] for day in frozen_dates}
    cancelled = {index[day] for day in cancel_pending_dates}
    calls = {index[day] for day in schedule.call_dates}
    modes: list[tuple[int, ...]] = []
    for row in matrix:
        mode_row = []
        for value in row:
            if terms.threshold_received == terms.threshold_posted == 0.0:
                mode_row.append(1)  # signed target is linear everywhere
                continue
            if value == terms.threshold_received or value == -terms.threshold_posted:
                raise ValueError("collateral AAD is undefined at a threshold kink")
            mode_row.append(1 if value > terms.threshold_received else
                            -1 if value < -terms.threshold_posted else 0)
        modes.append(tuple(mode_row))

    settled = [float(initial_vm)] * paths
    pending: list[tuple[int, list[float]]] = []
    active: list[tuple[bool, ...]] = [tuple(False for _ in range(paths)) for _ in dates]
    due_indices = [-1] * len(dates)
    factors_rows: list[tuple[float, ...]] = []
    settled_live = np.zeros(paths, dtype=bool)
    previous = dates[0]
    for i, day in enumerate(dates):
        if i > stop:
            factors_rows.append((1.0,) * paths)
            continue
        if (day > previous and terms.remuneration_spread_receive != terms.remuneration_spread_pay
                and np.any((np.asarray(settled) == 0.0) & settled_live)):
            raise ValueError("collateral AAD is undefined at an asymmetric remuneration sign kink")
        factors = _remuneration_factors(previous, day, terms, remuneration_fixings, settled)
        factors_rows.append(tuple(float(x) for x in factors))
        settled = [x * f for x, f in zip(settled, factors)]
        for due, transfer in tuple(pending):
            if due == i:
                settled = [x + y for x, y in zip(settled, transfer)]
                settled_live |= active[index[day - timedelta(days=terms.settlement_lag_days)]]
                pending.remove((due, transfer))
        if i in calls and i not in frozen:
            pending_total = [sum(transfer[p] for _, transfer in pending) for p in range(paths)]
            residual = [
                (matrix[i, p] - terms.threshold_received if modes[i][p] == 1 else
                 matrix[i, p] + terms.threshold_posted if modes[i][p] == -1 else 0.0)
                - settled[p] - pending_total[p]
                for p in range(paths)
            ]
            if terms.minimum_transfer_amount > 0 and any(abs(x) == terms.minimum_transfer_amount for x in residual):
                raise ValueError("collateral AAD is undefined at an MTA kink")
            row_active = tuple(abs(x) >= terms.minimum_transfer_amount for x in residual)
            active[i] = row_active
            if any(row_active):
                due_day = day + timedelta(days=terms.settlement_lag_days)
                if due_day not in index:
                    raise ValueError("settlement date is missing from the exact value grid")
                due = index[due_day]
                due_indices[i] = due
                transfer = [x if row_active[p] else 0.0 for p, x in enumerate(residual)]
                if due == i:
                    settled = [x + y for x, y in zip(settled, transfer)]
                    settled_live |= row_active
                else:
                    pending.append((due, transfer))
        if i in cancelled:
            pending.clear()
        previous = day
    tape = FrozenCollateralTape(dates, tuple(sorted(calls)), tuple(sorted(frozen)),
                                tuple(sorted(cancelled)), tuple(modes), tuple(active),
                                tuple(due_indices), tuple(factors_rows), float(initial_vm),
                                terms, paths, stop)
    replay = replay_frozen_collateral(matrix, tape, backend=NumericalBackend.numpy())
    for computed, expected in zip((replay.settled, replay.pending, replay.target),
                                  (native.settled, native.pending, native.target), strict=True):
        if not np.allclose(computed, expected, rtol=1e-13, atol=1e-10):
            raise ValueError("frozen collateral tape does not reproduce native ledger")
    return tape


def replay_frozen_collateral(values, tape: FrozenCollateralTape, *,
                             backend: NumericalBackend | None = None) -> CollateralAdjointPaths:
    """Replay a tape on NumPy or Torch values without changing its decisions."""
    backend = backend or NumericalBackend.torch()
    matrix = backend.array(values) if not hasattr(values, "shape") else values
    backend.validate(matrix)
    if matrix.ndim != 2 or matrix.shape != (len(tape.dates), tape.path_count):
        raise ValueError("collateral values do not match the frozen tape axes")
    if backend.identity.name == "torch":
        import torch
        bool_mask = lambda row: torch.tensor(
            tuple(bool(x) for x in row), dtype=torch.bool, device=matrix.device)
    else:
        bool_mask = lambda row: np.asarray(row, dtype=bool)
    settled = backend.array(np.full(tape.path_count, tape.initial_vm, dtype=np.float64))
    pending: list[tuple[int, object]] = []
    settled_rows, pending_rows, target_rows = [], [], []
    for i in range(len(tape.dates)):
        factor = backend.array(np.asarray(tape.remuneration_factors[i], dtype=np.float64))
        settled = settled * factor
        if i <= tape.stop_index:
            for due, transfer in tuple(pending):
                if due == i:
                    settled = settled + transfer
                    pending.remove((due, transfer))
        value_row = matrix[i]
        zero = settled * 0.0
        receive = value_row - tape.terms.threshold_received
        posted = value_row + tape.terms.threshold_posted
        mode = tape.target_modes[i]
        target = backend.where(bool_mask(tuple(x == 1 for x in mode)), receive, zero)
        target = target + backend.where(bool_mask(tuple(x == -1 for x in mode)), posted, zero)
        if i > tape.stop_index:
            settled_rows.append(settled)
            pending_rows.append(zero)
            target_rows.append(target)
            continue
        if i in tape.call_indices and i not in tape.frozen_indices:
            pending_total = settled * 0.0
            for _, transfer in pending:
                pending_total = pending_total + transfer
            residual = target - settled - pending_total
            transfer = backend.where(bool_mask(tape.transfer_active[i]), residual, zero)
            due = tape.transfer_due_indices[i]
            if due >= 0:
                if due == i:
                    settled = settled + transfer
                else:
                    pending.append((due, transfer))
        if i in tape.cancel_pending_indices:
            pending.clear()
        pending_total = settled * 0.0
        for _, transfer in pending:
            pending_total = pending_total + transfer
        settled_rows.append(settled)
        pending_rows.append(pending_total)
        target_rows.append(target)
    return CollateralAdjointPaths(backend.stack(settled_rows), backend.stack(pending_rows),
                                  backend.stack(target_rows), backend.identity)


def build_frozen_mpor_tape(
    dates: Sequence[date], values: Sequence[Sequence[float]],
    margin_schedule: MarginEventSchedule, closeout_schedule: CloseoutSchedule,
    terms: CsaTerms, *, remuneration_fixings: PathwiseFixingLedger | None = None,
    initial_vm: float = 0.0,
) -> FrozenMporTape:
    """Capture exact-date native closeout branch choices and accrual factors."""
    dates = tuple(dates)
    if dates != margin_schedule.dates:
        raise ValueError("value and margin schedule dates must match exactly")
    matrix = _matrix(values, dates)
    index = {day: i for i, day in enumerate(dates)}
    if (not all(day in index for day in closeout_schedule.default_dates)
            or not all(day in index for day in closeout_schedule.closeout_dates)):
        raise ValueError("MPOR default and closeout dates must lie on the exact value grid")
    tapes: list[FrozenCollateralTape] = []
    factors: list[tuple[float, ...]] = []
    for default, closeout in zip(closeout_schedule.default_dates,
                                 closeout_schedule.closeout_dates):
        tape = build_frozen_collateral_tape(
            dates, matrix, margin_schedule, terms,
            frozen_dates=(default,), cancel_pending_dates=(default,),
            stop_after=default,
            initial_vm=initial_vm, remuneration_fixings=remuneration_fixings,
        )
        # Replay the baseline with NumPy to obtain the native settled snapshot.
        snapshot = replay_frozen_collateral(
            matrix, tape, backend=NumericalBackend.numpy()).settled[index[default]]
        if closeout > default and terms.remuneration_spread_receive != terms.remuneration_spread_pay:
            live = np.zeros(matrix.shape[1], dtype=bool)
            for row, due in enumerate(tape.transfer_due_indices):
                if 0 <= due <= index[default]:
                    live |= tape.transfer_active[row]
            if np.any((snapshot == 0.0) & live):
                raise ValueError("MPOR AAD is undefined at a frozen remuneration sign kink")
        factors.append(tuple(float(x) for x in _remuneration_factors(
            default, closeout, terms, remuneration_fixings, list(snapshot))))
        tapes.append(tape)
    return FrozenMporTape(
        dates, tuple(index[d] for d in closeout_schedule.default_dates),
        tuple(index[d] for d in closeout_schedule.closeout_dates), tuple(tapes),
        tuple(factors), matrix.shape[1],
    )


def replay_frozen_mpor(values, tape: FrozenMporTape, *, gap_cashflows=None,
                       backend: NumericalBackend | None = None) -> MporAdjointPaths:
    """Replay stable MPOR exposure on NumPy or Torch values.

    ``gap_cashflows`` is an optional graph-bearing ``[default,path]`` matrix
    already accumulated to closeout.  It is deliberately not generated here:
    callers must use the same typed gap ledger and accumulation policy as the
    native closeout implementation.  Exercise decisions and policy-dependent
    gap amounts are consequently outside this frozen arithmetic kernel.
    """
    backend = backend or NumericalBackend.torch()
    matrix = backend.array(values) if not hasattr(values, "shape") else values
    backend.validate(matrix)
    if matrix.ndim != 2 or matrix.shape != (len(tape.dates), tape.path_count):
        raise ValueError("MPOR values do not match the frozen tape axes")
    gap = None
    if gap_cashflows is not None:
        gap = backend.array(gap_cashflows) if not hasattr(gap_cashflows, "shape") else gap_cashflows
        backend.validate(gap)
        if gap.ndim != 2 or gap.shape != (len(tape.default_indices), tape.path_count):
            raise ValueError("MPOR gap cashflows do not match the frozen event/path axes")
    frozen_rows, exposure_rows = [], []
    for event, (default_i, closeout_i) in enumerate(
            zip(tape.default_indices, tape.closeout_indices)):
        state = replay_frozen_collateral(
            matrix, tape.collateral_tapes[event], backend=backend)
        factor = backend.array(np.asarray(tape.accrual_factors[event], dtype=np.float64))
        frozen = state.settled[default_i] * factor
        # Preserve native floating-point order: even a tiny discrepancy can
        # change which side of the piecewise credit objective is selected.
        exposure = (matrix[closeout_i] if gap is None else matrix[closeout_i] + gap[event]) - frozen
        frozen_rows.append(frozen)
        exposure_rows.append(exposure)
    return MporAdjointPaths(backend.stack(exposure_rows),
                            backend.stack(frozen_rows), backend.identity)


__all__ = ["FrozenCollateralTape", "CollateralAdjointPaths", "FrozenMporTape",
           "MporAdjointPaths", "build_frozen_collateral_tape",
           "replay_frozen_collateral", "build_frozen_mpor_tape",
           "replay_frozen_mpor"]
