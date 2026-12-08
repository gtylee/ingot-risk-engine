"""Typed output for bounded physical swaption path marks."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime

import numpy as np

from ingot.scenario_identity import ScenarioIdentity


@dataclass(frozen=True, slots=True)
class LgmExercisePathValues:
    """Raw and once-deflated ``[date,path]`` marks in a named LGM measure.

    After the selected notice, the signed mark is the sum of remaining
    underlying obligations and pending fee value. Paid fees and coupon amounts
    are recorded as separate signed, dated cashflows; neither remains in the
    post-payment mark. ``deflated_exercise_payoffs`` records the selected
    stopping-event payoff (zero for lapsed paths) rather than fitted marks.
    The training identity and fingerprint identify which paths trained policy.
    """

    trade_id: str
    currency: str
    dates: tuple[date, ...]
    identity: ScenarioIdentity
    raw_marks: np.ndarray
    deflated_marks: np.ndarray
    numeraire_values: np.ndarray
    remaining_obligation_marks: np.ndarray
    pending_fee_marks: np.ndarray
    paid_fee_cashflows: np.ndarray
    paid_coupon_cashflows: np.ndarray
    exercise_event_by_path: tuple[int, ...]
    exercise_dates: tuple[date, ...]
    notice_dates: tuple[date, ...]
    fee_payment_dates: tuple[date, ...]
    projection_index: str
    projection_curve_reference: str
    discount_curve_fingerprint: str
    projection_curve_fingerprint: str
    model_fingerprints: tuple[tuple[str, str], ...]
    model_spec_fingerprint: str
    path_arrays_fingerprint: str
    deflated_exercise_payoffs: np.ndarray
    policy_training_identity: ScenarioIdentity
    policy_training_path_fingerprint: str
    independent_policy: bool
    scope: str = "controlled_lgm_measure_physical_swaption_path_marks"

    def __post_init__(self) -> None:
        dates = tuple(self.dates)
        exercise_dates, notice_dates = tuple(self.exercise_dates), tuple(self.notice_dates)
        fee_dates = tuple(self.fee_payment_dates)
        shape = (len(dates), len(self.identity.path_ids))
        event_dates = (*exercise_dates, *notice_dates, *fee_dates)
        if (any(not isinstance(day, date) or isinstance(day, datetime)
                for day in (*dates, *event_dates))
                or any(a >= b for a, b in zip(dates, dates[1:]))
                or any(a >= b for a, b in zip(exercise_dates, exercise_dates[1:]))
                or any(a >= b for a, b in zip(notice_dates, notice_dates[1:]))
                or any(payment < notice for payment, notice in zip(fee_dates, notice_dates))):
            raise ValueError("exercise path event dates must be ordered calendar dates")
        if (not self.trade_id or self.currency.upper() != self.identity.measure_currency
                or self.currency.upper() != self.identity.base_currency
                or self.identity.measure != "LGM" or not dates
                or dates[0] != self.identity.clock_reference_date
                or len(exercise_dates) != len(notice_dates)
                or (fee_dates and len(fee_dates) != len(exercise_dates))
                or not self.projection_index or not self.projection_curve_reference
                or not self.discount_curve_fingerprint
                or not self.projection_curve_fingerprint or not self.model_fingerprints
                or not self.model_spec_fingerprint or len(self.path_arrays_fingerprint) != 64):
            raise ValueError("exercise path values require a complete LGM measure and event identity")
        matrices = {}
        for name in ("raw_marks", "deflated_marks", "numeraire_values",
                     "remaining_obligation_marks", "pending_fee_marks", "paid_fee_cashflows",
                     "paid_coupon_cashflows"):
            value = np.array(getattr(self, name), dtype=float, copy=True)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"{name} must be finite [date,path] values")
            if name == "numeraire_values" and np.any(value <= 0):
                raise ValueError("numeraire_values must be positive")
            value.setflags(write=False)
            matrices[name] = value
        if not np.allclose(matrices["raw_marks"] / matrices["numeraire_values"],
                           matrices["deflated_marks"], rtol=1e-13, atol=1e-12):
            raise ValueError("deflated marks must be raw marks divided by the recorded numeraire once")
        if not np.allclose(matrices["numeraire_values"][0], 1.0, rtol=0.0, atol=1e-12):
            raise ValueError("exercise result numeraire must be normalized to N(0)=1")
        events = tuple(self.exercise_event_by_path)
        if len(events) != shape[1] or any(type(value) is not int or value < -1
                                          or value >= len(exercise_dates) for value in events):
            raise ValueError("exercise event indices must align with the path identity")
        payoffs = np.array(self.deflated_exercise_payoffs, dtype=float, copy=True)
        if (payoffs.shape != (shape[1],) or not np.isfinite(payoffs).all()
                or any(payoffs[path] != 0.0 for path, event in enumerate(events) if event < 0)):
            raise ValueError("exercise stopping payoffs must match the selected events and path axis")
        if (not isinstance(self.policy_training_identity, ScenarioIdentity)
                or self.policy_training_identity.base_currency != self.identity.base_currency
                or self.policy_training_identity.measure_currency != self.identity.measure_currency
                or self.policy_training_identity.measure != self.identity.measure
                or self.policy_training_identity.day_counter != self.identity.day_counter
                or self.policy_training_identity.clock_reference_date != self.identity.clock_reference_date
                or len(self.policy_training_path_fingerprint) != 64
                or not isinstance(self.independent_policy, bool)
                or self.independent_policy != (self.policy_training_identity.run_id != self.identity.run_id)
                or (self.independent_policy and self.policy_training_path_fingerprint == self.path_arrays_fingerprint)):
            raise ValueError("exercise policy training identity and independence designation are inconsistent")
        payoffs.setflags(write=False)
        object.__setattr__(self, "deflated_exercise_payoffs", payoffs)
        for path, event in enumerate(events):
            if event >= 0:
                start = dates.index(notice_dates[event])
                at_notice = (matrices["raw_marks"][start, path]
                             + matrices["paid_fee_cashflows"][start, path]
                             + matrices["paid_coupon_cashflows"][start, path])
                if not np.isclose(at_notice / matrices["numeraire_values"][start, path],
                                  payoffs[path], rtol=1e-12, atol=1e-9):
                    raise ValueError("selected stopping payoff must reconcile to the mark and same-day payments")
                if not np.allclose(
                        matrices["raw_marks"][start:, path],
                        matrices["remaining_obligation_marks"][start:, path]
                        + matrices["pending_fee_marks"][start:, path],
                        rtol=1e-13, atol=1e-9):
                    raise ValueError("exercised marks must equal remaining obligations plus pending fees")
                if (np.any(matrices["paid_fee_cashflows"][:start, path] != 0)
                        or np.any(matrices["paid_coupon_cashflows"][:start, path] != 0)):
                    raise ValueError("exercise payment ledger may not precede selected notice")
            elif (np.any(matrices["paid_fee_cashflows"][:, path] != 0)
                  or np.any(matrices["paid_coupon_cashflows"][:, path] != 0)):
                raise ValueError("an unexercised path may not pay exercise fees or coupons")
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "exercise_dates", exercise_dates)
        object.__setattr__(self, "notice_dates", notice_dates)
        object.__setattr__(self, "fee_payment_dates", fee_dates)
        object.__setattr__(self, "currency", self.currency.upper())
        object.__setattr__(self, "exercise_event_by_path", events)
        object.__setattr__(self, "model_fingerprints", tuple(self.model_fingerprints))
        for name, value in matrices.items():
            object.__setattr__(self, name, value)


__all__ = ["LgmExercisePathValues"]
