"""Resolve immediate convertible exercise events on QuantLib's uniform CRR grid."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import floor

import QuantLib as ql

from ingot.cashflows.schedules import _ql_date
from ingot.errors import UnsupportedInputError
from ingot.products.callable_bond_terms import ResolvedBondExercise, resolve_exercise_redemption
from ingot.products.convertible_terms import (
    ConvertibleBondContract, ConvertibleCallability, ConvertibleSoftCall, redemption_exercise,
)


@dataclass(frozen=True, slots=True)
class ResolvedConvertibleRights:
    """Surviving conversion dates/window and explicit past-right acknowledgement."""

    exercise_style: str
    conversion_dates: tuple[date, ...]
    acknowledged_past_conversion_dates: tuple[date, ...]
    callability: tuple[ConvertibleCallability, ...]
    acknowledged_past_callability: tuple[ConvertibleCallability, ...]

    def ql_exercise(self):
        days = tuple(_ql_date(day) for day in self.conversion_dates)
        if self.exercise_style == "American":
            return ql.AmericanExercise(days[0], days[-1])
        if self.exercise_style == "Bermudan":
            return ql.BermudanExercise(list(days))
        return ql.EuropeanExercise(days[-1])


@dataclass(frozen=True, slots=True)
class ResolvedConvertibleCallability:
    """Contractual right, effective money on full face and optional stock trigger."""

    event: ConvertibleCallability
    redemption: ResolvedBondExercise
    trigger_price_per_share: float | None


def live_convertible_rights(contract: ConvertibleBondContract, asof: date) -> ResolvedConvertibleRights:
    """Mark after as-of dated events; a continuous American window can remain live."""
    dates = contract.exercise_dates
    if asof >= contract.exercise_date:
        raise UnsupportedInputError("convertible exercise must be after market asof")
    if contract.exercise_style == "American":
        # Do not feed negative stopping times to a uniform QL grid. An
        # elapsed window start is acknowledged, then clipped to live asof.
        past_conversion = (dates[0],) if dates[0] < asof else ()
        live_conversion = (max(dates[0], asof), dates[-1])
    else:
        # On-date discrete decisions are already past under this convention.
        past_conversion = tuple(day for day in dates if day <= asof)
        live_conversion = tuple(day for day in dates if day > asof)
    past_calls = tuple(event for event in contract.callability
                       if redemption_exercise(event).exercise_date <= asof)
    live_calls = tuple(event for event in contract.callability
                       if redemption_exercise(event).exercise_date > asof)
    if (past_conversion or past_calls) and not contract.past_exercises_not_taken:
        raise UnsupportedInputError(
            "outstanding convertible requires explicit acknowledgement that past exercises were not taken")
    return ResolvedConvertibleRights(contract.exercise_style, live_conversion, past_conversion,
                                     live_calls, past_calls)


def _uniform_grid_index(time: float, dt: float, steps: int) -> int:
    # QL TimeGrid::closestIndex uses the nearer uniform node and chooses
    # the earlier node on a tie. This check is geometry only, not pricing.
    low = max(0, min(steps, floor(time / dt)))
    high = min(steps, low + 1)
    return high if high * dt - time < time - low * dt else low


def validate_convertible_event_grid(
    contract: ConvertibleBondContract, rights: ResolvedConvertibleRights,
    *, asof: date, day_counter, time_steps: int,
) -> None:
    """Reject distinct early-option/coupon dates collapsing onto one CRR node.

    Same contractual date is allowed: QL applies call/put, adds coupons,
    then handles voluntary conversion. A continuous American window is not
    a sequence of discrete events, just two boundary dates on this grid.
    """
    if rights.exercise_style == "European" and not rights.callability:
        # Preserve the established maturity-only uniform coupon approximation.
        return
    start = _ql_date(asof)
    dt = day_counter.yearFraction(start, _ql_date(contract.exercise_date)) / time_steps
    dates = {asof, *rights.conversion_dates,
             *(coupon.payment_date for coupon in contract.coupon_schedule if coupon.payment_date > asof),
             *(redemption_exercise(event).exercise_date for event in rights.callability)}
    occupied: dict[int, date] = {}
    for day in sorted(dates):
        node = _uniform_grid_index(day_counter.yearFraction(start, _ql_date(day)), dt, time_steps)
        if node in occupied:
            raise UnsupportedInputError(
                f"distinct convertible event dates {occupied[node]} and {day} collide on CRR lattice node {node}; "
                "increase time_steps to keep exercise and coupon events distinct")
        occupied[node] = day


def resolve_convertible_callability(
    contract: ConvertibleBondContract, rights: ResolvedConvertibleRights, underlying,
) -> tuple[ql.CallabilitySchedule, tuple[ResolvedConvertibleCallability, ...]]:
    """Pass exact dirty quote amounts and one-observation triggers to QL."""
    schedule = ql.CallabilitySchedule()
    resolved = []
    payment_dates = {coupon.payment_date for coupon in contract.coupon_schedule}
    for event in rights.callability:
        exercise = redemption_exercise(event)
        day = _ql_date(exercise.exercise_date)
        amount = resolve_exercise_redemption(
            exercise, accrued_per100=float(underlying.accruedAmount(day)),
            face_amount=contract.bond.face_amount,
            coupon_paid_separately=exercise.exercise_date in payment_dates,
        )
        price = ql.BondPrice(amount.effective_dirty_price_per100, ql.BondPrice.Dirty)
        trigger = None
        if isinstance(event, ConvertibleSoftCall):
            if not hasattr(ql, "SoftCallability"):
                raise UnsupportedInputError("installed QuantLib does not expose convertible SoftCallability")
            schedule.append(ql.SoftCallability(price, day, event.trigger_ratio))
            trigger = contract.redemption_conversion_price * event.trigger_ratio
        else:
            kind = ql.Callability.Call if exercise.exercise_type == "Call" else ql.Callability.Put
            schedule.append(ql.Callability(price, kind, day))
        resolved.append(ResolvedConvertibleCallability(event, amount, trigger))
    return schedule, tuple(resolved)
