"""Immutable exercise terms shared by product input adapters and lifecycle code."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum
from math import isfinite


class ExerciseStyle(str, Enum):
    EUROPEAN = "European"
    BERMUDAN = "Bermudan"
    AMERICAN = "American"


class ExerciseSettlement(str, Enum):
    CASH = "Cash"
    PHYSICAL = "Physical"


class SettlementMethod(str, Enum):
    PHYSICAL_OTC = "PhysicalOTC"
    PHYSICAL_CLEARED = "PhysicalCleared"
    PAR_YIELD_CURVE = "ParYieldCurve"
    COLLATERALIZED_CASH_PRICE = "CollateralizedCashPrice"


class FeeSettlementReference(str, Enum):
    EXERCISE_DATE = "exercise_date"
    NOTICE_DATE = "notice_date"


class PaymentRelativeTo(str, Enum):
    """ORE option payment rules reference the contractual expiry or exercise."""

    EXPIRY = "Expiry"
    EXERCISE = "Exercise"


@dataclass(frozen=True, slots=True)
class HistoricalExercise:
    """Source-recorded exercise; price is present only for a cash obligation."""

    recorded_date: date
    matched_exercise_date: date
    cash_amount: float | None = None
    cash_payment_date: date | None = None

    def __post_init__(self) -> None:
        _calendar_date(self.recorded_date, "historical exercise recorded_date")
        _calendar_date(self.matched_exercise_date, "historical exercise matched_exercise_date")
        if self.cash_amount is not None and (isinstance(self.cash_amount, bool)
                or not isinstance(self.cash_amount, (int, float)) or not isfinite(self.cash_amount)):
            raise ValueError("historical exercise cash amount must be finite")
        if self.cash_payment_date is not None:
            _calendar_date(self.cash_payment_date, "historical exercise cash_payment_date")
        if (self.cash_amount is None) != (self.cash_payment_date is None):
            raise ValueError("historical cash exercise amount and payment date must be supplied together")


@dataclass(frozen=True, slots=True)
class ExercisePeriod:
    """A nonnegative ORE calendar period with a preserved unit."""

    length: int
    unit: str

    def __post_init__(self) -> None:
        if isinstance(self.length, bool) or not isinstance(self.length, int) or self.length < 0:
            raise ValueError("exercise period length must be a nonnegative integer")
        unit = self.unit.strip().upper() if isinstance(self.unit, str) else ""
        if unit not in {"D", "W", "M", "Y"}:
            raise ValueError("exercise period unit must be D, W, M, or Y")
        object.__setattr__(self, "unit", unit)

    def __str__(self) -> str:
        return f"{self.length}{self.unit}"


@dataclass(frozen=True, slots=True)
class ExerciseFeeTerm:
    """Raw ORE exercise fee node; currency is inherited from its trade."""

    amount: float
    kind: str = "Absolute"
    start_date: date | None = None

    def __post_init__(self) -> None:
        if isinstance(self.amount, bool) or not isinstance(self.amount, (int, float)) or not isfinite(self.amount):
            raise ValueError("exercise fee amount must be finite")
        kind = self.kind.strip().title() if isinstance(self.kind, str) else ""
        if kind not in {"Absolute", "Percentage"}:
            raise ValueError("pinned ORE exercise fee type must be Absolute or Percentage")
        object.__setattr__(self, "amount", float(self.amount))
        object.__setattr__(self, "kind", kind)
        if self.start_date is not None:
            _calendar_date(self.start_date, "exercise fee start_date")


@dataclass(frozen=True, slots=True)
class ExerciseLifecycleTerms:
    """Resolved exercise, notice, fee, and settlement terms for one option.

    `exercise_dates` retains the contractual ORE dates. `effective_exercise_dates`
    and `notice_dates` carry the American first-date as-of clamp and notice
    calendar calculation. Bermudan/European alive-date filtering still depends
    on the underlying legs and is deliberately left to product assembly.
    """

    style: ExerciseStyle
    exercise_dates: tuple[date, ...]
    effective_exercise_dates: tuple[date, ...]
    notice_dates: tuple[date, ...]
    notice_period: ExercisePeriod
    notice_calendar: str | None
    notice_convention: str
    settlement: ExerciseSettlement
    settlement_method: SettlementMethod
    option_payment_dates: tuple[date, ...]
    payoff_at_expiry: bool
    mid_coupon_exercise: bool
    automatic_exercise: bool
    exercise_fraction: float = 1.0
    exercise_fees: tuple[ExerciseFeeTerm, ...] = ()
    fee_settlement_period: ExercisePeriod = ExercisePeriod(0, "D")
    fee_settlement_calendar: str | None = None
    fee_settlement_convention: str = "Unadjusted"
    fee_settlement_reference: FeeSettlementReference = FeeSettlementReference.EXERCISE_DATE
    fee_payment_dates: tuple[date, ...] = ()
    payment_relative_to: PaymentRelativeTo = PaymentRelativeTo.EXPIRY
    historical_exercise: HistoricalExercise | None = None

    def __post_init__(self) -> None:
        style = ExerciseStyle(self.style)
        settlement = ExerciseSettlement(self.settlement)
        method = SettlementMethod(self.settlement_method)
        object.__setattr__(self, "style", style)
        object.__setattr__(self, "settlement", settlement)
        object.__setattr__(self, "settlement_method", method)
        object.__setattr__(self, "fee_settlement_reference", FeeSettlementReference(self.fee_settlement_reference))
        object.__setattr__(self, "payment_relative_to", PaymentRelativeTo(self.payment_relative_to))

        dates = _dates(self.exercise_dates, "exercise_dates")
        effective = _dates(self.effective_exercise_dates, "effective_exercise_dates")
        notices = _dates(self.notice_dates, "notice_dates")
        payments = _dates(self.option_payment_dates, "option_payment_dates")
        fee_payments = _dates(self.fee_payment_dates, "fee_payment_dates")
        if not dates:
            raise ValueError("exercise_dates must not be empty")
        expected = 1 if style == ExerciseStyle.EUROPEAN else 2 if style == ExerciseStyle.AMERICAN else None
        if expected is not None and len(dates) != expected:
            raise ValueError(f"{style.value} exercise requires exactly {expected} date(s)")
        if style == ExerciseStyle.BERMUDAN and not dates:
            raise ValueError("Bermudan exercise requires at least one date")
        if any(len(values) != len(dates) for values in (effective, notices, payments)):
            raise ValueError("effective, notice, and option payment dates must align with exercise dates")
        if fee_payments and len(fee_payments) != len(dates):
            raise ValueError("fee payment dates must align with exercise dates")
        object.__setattr__(self, "exercise_dates", dates)
        object.__setattr__(self, "effective_exercise_dates", effective)
        object.__setattr__(self, "notice_dates", notices)
        object.__setattr__(self, "option_payment_dates", payments)
        object.__setattr__(self, "fee_payment_dates", fee_payments)

        periods = (self.notice_period, self.fee_settlement_period)
        if any(not isinstance(value, ExercisePeriod) for value in periods):
            raise ValueError("notice and fee settlement periods must be ExercisePeriod values")
        if not isinstance(self.payoff_at_expiry, bool) or not isinstance(self.mid_coupon_exercise, bool):
            raise ValueError("payoff_at_expiry and mid_coupon_exercise must be bool")
        if not isinstance(self.automatic_exercise, bool):
            raise ValueError("automatic_exercise must be bool")
        if isinstance(self.exercise_fraction, bool) or not isinstance(self.exercise_fraction, (int, float)) \
                or not isfinite(self.exercise_fraction):
            raise ValueError("exercise_fraction must be finite")
        if float(self.exercise_fraction) != 1.0:
            raise ValueError("partial exercise is unsupported; only full exercise is represented")
        object.__setattr__(self, "exercise_fraction", 1.0)

        allowed = ({SettlementMethod.PHYSICAL_OTC, SettlementMethod.PHYSICAL_CLEARED}
                   if settlement == ExerciseSettlement.PHYSICAL else
                   {SettlementMethod.PAR_YIELD_CURVE, SettlementMethod.COLLATERALIZED_CASH_PRICE})
        if method not in allowed:
            raise ValueError(f"settlement method {method.value} is incompatible with {settlement.value} settlement")

        for name in ("notice_calendar", "fee_settlement_calendar"):
            value = getattr(self, name)
            if value is not None:
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{name} must be a nonempty resolved ORE calendar name or None")
                object.__setattr__(self, name, value.strip())
        for name in ("notice_convention", "fee_settlement_convention"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty ORE business-day convention")
            object.__setattr__(self, name, value.strip())
        fees = tuple(self.exercise_fees)
        if any(not isinstance(fee, ExerciseFeeTerm) for fee in fees):
            raise ValueError("exercise_fees must contain ExerciseFeeTerm values")
        _validate_fee_schedule(fees)
        expected_fee_reference = (FeeSettlementReference.NOTICE_DATE if style == ExerciseStyle.AMERICAN
                                  else FeeSettlementReference.EXERCISE_DATE)
        if self.fee_settlement_reference != expected_fee_reference:
            raise ValueError(f"{style.value} exercise fees settle relative to {expected_fee_reference.value}")
        if style == ExerciseStyle.AMERICAN and fees and len(fees) != 1:
            raise ValueError("American exercise accepts exactly one exercise fee")
        if fees and len(fee_payments) != len(dates):
            raise ValueError("exercise fees require resolved fee payment dates aligned to exercise dates")
        if not fees and fee_payments:
            raise ValueError("fee payment dates cannot be present without exercise fees")
        object.__setattr__(self, "exercise_fees", fees)
        if self.historical_exercise is not None and not isinstance(self.historical_exercise, HistoricalExercise):
            raise ValueError("historical_exercise must be a HistoricalExercise value")
        if (style != ExerciseStyle.AMERICAN and self.historical_exercise is not None
                and self.historical_exercise.matched_exercise_date not in dates):
            raise ValueError("historical exercise must match a contractual exercise date")


def _calendar_date(value: date, field: str) -> None:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise ValueError(f"{field} must be a calendar date")


def _dates(values: tuple[date, ...], field: str) -> tuple[date, ...]:
    result = tuple(values)
    for value in result:
        _calendar_date(value, field)
    if any(left >= right for left, right in zip(result, result[1:])):
        raise ValueError(f"{field} must be strictly increasing and unique")
    return result


def _validate_fee_schedule(fees: tuple[ExerciseFeeTerm, ...]) -> None:
    if not fees:
        return
    starts = tuple(fee.start_date for fee in fees)
    dated = tuple(value for value in starts if value is not None)
    if dated and (starts[0] is not None or any(value is None for value in starts[1:])):
        raise ValueError("dated exercise fees need an undated base followed by dated changes")
    if any(left >= right for left, right in zip(dated, dated[1:])):
        raise ValueError("exercise fee start dates must be strictly increasing")
