"""Frozen physical exercise payment selection, not optimal-policy AAD."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from ingot.numerical.backend import NumericalBackend
from ingot.scenario_pricing.lgm_exercise_path_types import LgmExercisePathValues
from ingot.scenario_pricing.lgm_exercise_policy import exercise_decisions


@dataclass(frozen=True, slots=True)
class FrozenExerciseCashflows:
    """The native selected notice for each path, with its exact ledger axes."""

    reference: LgmExercisePathValues

    def __post_init__(self):
        if not isinstance(self.reference, LgmExercisePathValues):
            raise TypeError("native physical exercise path result required")

    @property
    def shape(self):
        return (len(self.reference.notice_dates), len(self.reference.dates),
                len(self.reference.identity.path_ids))


@dataclass(frozen=True, slots=True)
class ExerciseCashflowGraph:
    paid_fee_cashflows: object
    paid_coupon_cashflows: object

    @property
    def total_paid_cashflows(self):
        return self.paid_fee_cashflows + self.paid_coupon_cashflows


def stable_exercise_decisions(immediate, continuation):
    """Use the native stopping rule, but do not report a derivative at ties.

    This guard is for callers with actual intrinsic/continuation coordinates.
    Native zero-intrinsic policies deliberately continue; the clipped
    intrinsic alone cannot distinguish a smooth OTM point from a payoff kink.
    The conservative choice is to reject all equality, including zero/zero.
    """
    immediate, continuation = np.asarray(immediate, dtype=float), np.asarray(continuation, dtype=float)
    selected = exercise_decisions(immediate, continuation)
    if np.any(immediate == np.maximum(continuation, 0.0)):
        raise ValueError("exercise decision tie is not differentiable; use directional or recalculated policy bumps")
    return selected


def prepare_frozen_exercise_cashflows(reference: LgmExercisePathValues, fee_by_event,
                                      coupon_by_event) -> FrozenExerciseCashflows:
    """Verify event-conditional paid cashflows reproduce the native ledger.

    Each candidate has [notice,date,path] order and represents signed paid
    amounts *conditional on that notice being selected*. The native output
    binds trade, exact dates, path order, notice choices and payment policy.
    No claim is made that the selection remains optimal under a perturbation.
    """
    if not isinstance(reference, LgmExercisePathValues):
        raise TypeError("native physical exercise path result required")
    plan = FrozenExerciseCashflows(reference)
    ops = NumericalBackend.numpy()
    replay = replay_frozen_exercise_cashflows(plan, np.asarray(fee_by_event, dtype=np.float64),
                                              np.asarray(coupon_by_event, dtype=np.float64), backend=ops)
    for actual, expected in ((replay.paid_fee_cashflows, reference.paid_fee_cashflows),
                             (replay.paid_coupon_cashflows, reference.paid_coupon_cashflows)):
        if not np.allclose(actual, expected, rtol=1e-13, atol=1e-9):
            raise ValueError("frozen exercise payments do not reproduce native ledger")
    return plan


def replay_frozen_exercise_cashflows(plan: FrozenExerciseCashflows, fee_by_event,
                                     coupon_by_event, *, backend: NumericalBackend,
                                     policy: str = "frozen") -> ExerciseCashflowGraph:
    """Select signed cashflows on the frozen native policy without detaching.

    The caller must provide graph-bearing conditional amounts from their
    own cashflow valuation kernel. Refitting regression, recalculating
    exercise, pre-notice option marks, partial exercise and graph construction
    for the underlying coupon amounts remain outside this selector.
    """
    if policy != "frozen":
        raise ValueError("recalculated exercise policy AAD is unsupported; rerun native exercise for bumps")
    if not isinstance(plan, FrozenExerciseCashflows):
        raise TypeError("typed frozen exercise plan required")
    fees, coupons = backend.array(fee_by_event), backend.array(coupon_by_event)
    if fees.shape != plan.shape or coupons.shape != plan.shape:
        raise ValueError("exercise candidate cashflow arrays must match [notice,date,path] axes")
    events = np.asarray(plan.reference.exercise_event_by_path, dtype=int)
    if backend.identity.name == "torch":
        import torch
        mask = torch.tensor(np.arange(plan.shape[0])[:, None, None] == events[None, None, :],
                            dtype=torch.bool, device=fees.device)
    else:
        mask = np.arange(plan.shape[0])[:, None, None] == events[None, None, :]
    zero = backend.array(0.0)
    return ExerciseCashflowGraph(backend.sum_axis(backend.where(mask, fees, zero), 0),
                                 backend.sum_axis(backend.where(mask, coupons, zero), 0))
