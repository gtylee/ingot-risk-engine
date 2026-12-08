"""Physical European/Bermudan exercise terms valued with QuantLib GSR."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite
from typing import Callable, Mapping

import QuantLib as ql

from ingot.lifecycle.exercise import (
    ExerciseLifecycleTerms,
    ExerciseSettlement,
    ExerciseStyle,
    SettlementMethod,
)
from ingot.products.bermudan_swaption import (
    BermudanPrice,
    BermudanSwaptionSpec,
    BermudanUnderlying,
    ExerciseFee,
    _rebates,
    _schedules,
    price_bermudan_swaption,
)
from ingot.products.gsr_event_fee_engine import price_with_event_fee_dates
from ingot.products.swap_leg_builder import (
    build_nonstandard_swap, coupon_legs, option_underlying_payer,
)


_CONVENTIONS = {
    "Following": ql.Following,
    "ModifiedFollowing": ql.ModifiedFollowing,
    "Preceding": ql.Preceding,
    "ModifiedPreceding": ql.ModifiedPreceding,
    "Unadjusted": ql.Unadjusted,
    "HalfMonthModifiedFollowing": ql.HalfMonthModifiedFollowing,
    "Nearest": ql.Nearest,
}


@dataclass(frozen=True, slots=True)
class RemainingObligations:
    """Underlying coupon accrual starts retained at one exercise notice."""

    exercise_date: date
    notice_date: date
    fixed_accrual_starts: tuple[date, ...]
    floating_accrual_starts: tuple[date, ...]


@dataclass(frozen=True, slots=True)
class ExerciseAwareSwaptionPrice:
    """One deterministic option PV plus each notice's residual coupon schedule."""

    style: ExerciseStyle
    price: BermudanPrice
    remaining_obligations: tuple[RemainingObligations, ...]

    @property
    def option_pv(self) -> float:
        return self.price.option_pv

    @property
    def signed_pv(self) -> float:
        return self.price.signed_pv


@dataclass(frozen=True, slots=True)
class ResidualCashflow:
    """One future fixed, floating, or exercise-fee cashflow after exercise."""

    leg: str
    payment_date: date
    amount: float
    present_value: float
    fixing_date: date | None = None


@dataclass(frozen=True, slots=True)
class ExercisedSwapMark:
    """Post-exercise value of the still-unpaid physical swap obligations."""

    exercise_date: date | None
    exercised: bool
    underlying_pv: float
    exercise_fee_pv: float
    total_pv: float
    cashflows: tuple[ResidualCashflow, ...]


def _pricing_spec(
    underlying: BermudanUnderlying,
    terms: ExerciseLifecycleTerms,
    *,
    long: bool,
    calendar_resolver: Callable[[str], ql.Calendar],
    allow_mid_coupon: bool = False,
) -> BermudanSwaptionSpec:
    if not isinstance(terms, ExerciseLifecycleTerms):
        raise ValueError("resolved ExerciseLifecycleTerms are required")
    if terms.style not in {ExerciseStyle.EUROPEAN, ExerciseStyle.BERMUDAN}:
        raise ValueError("the deterministic GSR slice supports European or Bermudan style")
    if terms.settlement is not ExerciseSettlement.PHYSICAL:
        raise ValueError("the deterministic GSR slice supports physical settlement only")
    if terms.settlement_method is not SettlementMethod.PHYSICAL_OTC:
        raise ValueError("the deterministic GSR slice supports PhysicalOTC settlement only")
    if not isinstance(long, bool):
        raise ValueError("long position flag must be bool")
    if terms.effective_exercise_dates != terms.exercise_dates:
        raise ValueError("pre-exercise European/Bermudan terms cannot carry an as-of exercise clamp")
    if terms.option_payment_dates != terms.exercise_dates:
        raise ValueError("custom option payment dates are unsupported by the physical GSR slice")
    if terms.mid_coupon_exercise and not allow_mid_coupon:
        raise ValueError("mid-coupon exercise is unsupported by the whole-coupon GSR slice")
    if terms.notice_period.unit != "D":
        raise ValueError("the GSR notice adapter supports day periods only")
    if terms.exercise_fees and terms.fee_settlement_period.unit != "D":
        raise ValueError("the GSR fee adapter supports day settlement periods only")

    notice_calendar = _calendar(terms.notice_calendar, calendar_resolver)
    fee_calendar = _calendar(terms.fee_settlement_calendar, calendar_resolver)
    fees = tuple(ExerciseFee(fee.amount, fee.kind, currency=underlying.currency,
                             start_date=fee.start_date) for fee in terms.exercise_fees)
    return BermudanSwaptionSpec(
        underlying=underlying,
        exercise_dates=terms.exercise_dates,
        exercise_fees=fees,
        long=long,
        notice_days=terms.notice_period.length,
        notice_calendar=notice_calendar,
        notice_convention=_convention(terms.notice_convention),
        settlement=terms.settlement.value,
        settlement_method=terms.settlement_method.value,
        fee_settlement_days=(terms.fee_settlement_period.length if fees else 0),
        fee_settlement_calendar=fee_calendar,
        fee_settlement_convention=_convention(terms.fee_settlement_convention),
    )


def _calendar(name: str | None, resolver: Callable[[str], ql.Calendar]) -> ql.Calendar:
    if name is None:
        return ql.NullCalendar()
    try:
        result = resolver(name)
    except Exception as exc:
        raise ValueError(f"exercise lifecycle calendar {name!r} is unresolved") from exc
    if not isinstance(result, ql.Calendar):
        raise ValueError(f"calendar resolver did not resolve {name!r}")
    return result


def _convention(name: str) -> int:
    try:
        return _CONVENTIONS[name]
    except KeyError as exc:
        raise ValueError(f"unsupported resolved exercise convention {name!r}") from exc


def _ql_date(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)


def _py_date(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _remaining_starts(schedule: ql.Schedule, notice: date) -> tuple[date, ...]:
    cutoff = _ql_date(notice)
    return tuple(_py_date(schedule[i]) for i in range(len(schedule) - 1)
                 if schedule[i] >= cutoff)


def price_exercise_aware_swaption(
    underlying: BermudanUnderlying,
    terms: ExerciseLifecycleTerms,
    *,
    long: bool,
    asof: date,
    calendar_resolver: Callable[[str], ql.Calendar],
    discount_curve: ql.YieldTermStructureHandle,
    forwarding_curve: ql.YieldTermStructureHandle,
    volatility: float,
    reversion: float,
    integration_points: int = 64,
) -> ExerciseAwareSwaptionPrice:
    """Price supported physical exercise terms and expose residual coupon starts.

    The GSR engine values the underlying swap from each notice event. The
    returned residual schedules make its whole-coupon exercise cutoffs visible.
    Deterministic post-exercise coupon marks are provided separately by
    :func:`mark_exercised_swaption`; American exercise and cash settlement are
    outside this pricing slice.
    """
    spec = _pricing_spec(underlying, terms, long=long,
                         calendar_resolver=calendar_resolver)
    try:
        price = price_bermudan_swaption(
            spec, asof=asof, discount_curve=discount_curve,
            forwarding_curve=forwarding_curve, volatility=volatility,
            reversion=reversion, integration_points=integration_points,
        )
    except ValueError as exc:
        if str(exc) != "fee settlement dates need different lags from exercise notice dates":
            raise
        price = price_with_event_fee_dates(
            spec, asof=asof, discount_curve=discount_curve,
            forwarding_curve=forwarding_curve, volatility=volatility,
            reversion=reversion, fee_payment_dates=terms.fee_payment_dates,
            integration_points=integration_points,
        )
    if price.notice_dates != terms.notice_dates:
        raise ValueError("resolved notice dates differ from the GSR pricing schedule")
    if price.rebate_payment_dates != terms.fee_payment_dates:
        raise ValueError("resolved fee payment dates differ from the GSR pricing schedule")

    fixed, floating = _schedules(underlying, allow_resolved=True)
    remaining = tuple(
        RemainingObligations(
            exercise_date=exercise,
            notice_date=notice,
            fixed_accrual_starts=_remaining_starts(fixed, notice),
            floating_accrual_starts=_remaining_starts(floating, notice),
        )
        for exercise, notice in zip(terms.exercise_dates, terms.notice_dates)
    )
    if any(not event.fixed_accrual_starts or not event.floating_accrual_starts for event in remaining):
        raise ValueError("an exercise event has no remaining fixed or floating coupons")
    return ExerciseAwareSwaptionPrice(terms.style, price, remaining)


def mark_exercised_swaption(
    underlying: BermudanUnderlying,
    terms: ExerciseLifecycleTerms,
    *,
    exercise_date: date | None,
    long: bool,
    asof: date,
    calendar_resolver: Callable[[str], ql.Calendar],
    discount_curve: ql.YieldTermStructureHandle,
    forwarding_curve: ql.YieldTermStructureHandle,
    historical_fixings: Mapping[date, float] | None = None,
) -> ExercisedSwapMark:
    """Mark a completed physical exercise from the remaining unpaid coupons.

    ``exercise_date=None`` represents a fully expired, unexercised option. An
    exercised event must be strictly before ``asof``; each past or same-day
    Ibor fixing needed by an unpaid coupon must be supplied explicitly.
    """
    spec = _pricing_spec(underlying, terms, long=long,
                         calendar_resolver=calendar_resolver)
    if isinstance(asof, datetime) or not isinstance(asof, date):
        raise ValueError("valuation date must be a calendar date")
    if exercise_date is not None and (isinstance(exercise_date, datetime)
                                      or not isinstance(exercise_date, date)):
        raise ValueError("exercise outcome date must be a calendar date or None")
    if exercise_date is None:
        if asof <= terms.exercise_dates[-1]:
            raise ValueError("an unexercised option is still live before its final exercise date")
        return ExercisedSwapMark(None, False, 0.0, 0.0, 0.0, ())
    if exercise_date not in terms.exercise_dates:
        raise ValueError("exercise outcome date must match a contractual exercise date")
    if asof <= exercise_date:
        raise ValueError("post-exercise mark requires a valuation date after exercise")

    q_asof = _ql_date(asof)
    try:
        discount_curve.currentLink()
        forwarding_curve.currentLink()
    except RuntimeError as exc:
        raise ValueError("discount and forwarding curves are required") from exc
    if discount_curve.referenceDate() != q_asof or forwarding_curve.referenceDate() != q_asof:
        raise ValueError("curve reference dates must equal valuation date")
    fixings: dict[date, float] = {}
    for fixing_date, raw_rate in (historical_fixings or {}).items():
        if (isinstance(fixing_date, datetime) or not isinstance(fixing_date, date)
                or isinstance(raw_rate, bool)):
            raise ValueError("historical fixings require calendar dates and finite rates")
        try:
            rate = float(raw_rate)
        except (TypeError, ValueError) as exc:
            raise ValueError("historical fixings require numeric finite rates") from exc
        if not isfinite(rate):
            raise ValueError("historical fixings require numeric finite rates")
        fixings[fixing_date] = rate

    fixed, floating = _schedules(underlying, allow_resolved=True)
    u = underlying
    event_index = terms.exercise_dates.index(exercise_date)
    notice_cutoff = _ql_date(terms.notice_dates[event_index])
    fixed_rates = u.fixed_rates or (u.fixed_rate,) * len(u.fixed_notionals)
    gearings = u.floating_gearings or (1.0,) * len(u.floating_notionals)
    spreads = u.floating_spreads or (0.0,) * len(u.floating_notionals)
    payment_convention = (u.payment_convention if u.payment_convention is not None
                          else ql.ModifiedFollowing)
    position = 1.0 if long else -1.0
    option_payer = option_underlying_payer(
        u.payer, long=long, reverse_legs_for_long=u.reverse_option_legs_for_long)
    fixed_sign, float_sign = ((-1.0, 1.0) if option_payer else (1.0, -1.0))
    events: list[ResidualCashflow] = []
    index = u.index.clone(forwarding_curve)
    coupons = coupon_legs(build_nonstandard_swap(
        u, fixed, floating, index=index, payer=option_payer))

    def add_coupon(leg: str, schedule: ql.Schedule, i: int, nominal: float,
                   rate: float, sign: float,
                   fixing_day: date | None = None) -> None:
        start, end = schedule[i], schedule[i + 1]
        if start < notice_cutoff:
            return
        payment = schedule.calendar().adjust(end, payment_convention)
        if payment <= q_asof:
            return
        accrual = coupons[0 if leg == "Fixed" else 1][i].accrualPeriod()
        amount = nominal * rate * accrual * sign * position
        discount = float(discount_curve.discount(payment))
        pv = amount * discount
        if not isfinite(amount) or not isfinite(pv):
            raise ValueError("residual coupon produced a nonfinite cashflow")
        events.append(ResidualCashflow(leg, _py_date(payment), amount, pv, fixing_day))

    for i, nominal in enumerate(u.fixed_notionals):
        add_coupon("Fixed", fixed, i, nominal, fixed_rates[i], fixed_sign)
    settings = ql.Settings.instance()
    original_evaluation_date = settings.evaluationDate
    try:
        settings.evaluationDate = q_asof
        for i, nominal in enumerate(u.floating_notionals):
            start = floating[i]
            if start < notice_cutoff:
                continue
            payment = floating.calendar().adjust(floating[i + 1], payment_convention)
            if payment <= q_asof:
                continue
            fixing_qdate = index.fixingDate(start)
            fixing_day = _py_date(fixing_qdate)
            if fixing_day <= asof:
                try:
                    rate = float(fixings[fixing_day])
                except KeyError as exc:
                    raise ValueError(f"historical Ibor fixing required for {fixing_day}") from exc
            else:
                try:
                    rate = float(index.fixing(fixing_qdate))
                except RuntimeError as exc:
                    raise ValueError(f"cannot forecast Ibor fixing for {fixing_day}") from exc
            all_in_rate = gearings[i] * rate + spreads[i]
            add_coupon("Floating", floating, i, nominal, all_in_rate,
                       float_sign, fixing_day)
    finally:
        settings.evaluationDate = original_evaluation_date

    underlying_pv = sum(item.present_value for item in events)
    fee_pv = 0.0
    if spec.exercise_fees:
        all_rebates, _ = _rebates(spec, fixed, floating)
        fee_date = terms.fee_payment_dates[event_index]
        if fee_date > asof:
            rebate = all_rebates[event_index] * position
            discount = float(discount_curve.discount(_ql_date(fee_date)))
            fee_pv = rebate * discount
            events.append(ResidualCashflow("ExerciseFee", fee_date, rebate,
                                           fee_pv, None))
    total = underlying_pv + fee_pv
    return ExercisedSwapMark(exercise_date, True, underlying_pv,
                             fee_pv, total, tuple(events))
