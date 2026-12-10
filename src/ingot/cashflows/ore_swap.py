"""Dated swap coupon valuation from explicit curves and fixing sources."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date
from math import exp, isfinite, log
from bisect import bisect_left
import QuantLib as ql
from collections.abc import Mapping, Sequence

from ingot.conventions.daycounts import day_counter
from ingot.conventions.indices import resolve_index
from ingot.conventions.calendar_adjustments import CalendarAdjustment
from .schedules import ScheduleCoupon, ScheduleTerms, compile_schedule, notional_exchange_payment_dates
from .ql_evaluation import (HistoricalIborCashflow, HistoricalOvernightCashflow,
                            DatedDiscountCurveInput, HistoricalIborEvaluationRequest,
                            HistoricalOvernightEvaluationRequest, QuantLibCouponContext,
                            evaluate_historical_ibor_batch, evaluate_historical_overnight_batch)


@dataclass(frozen=True, slots=True)
class SwapLegInput:
    """Resolved, source-independent inputs for one dated swap leg."""

    trade_id: str
    leg_number: int
    currency: str
    terms: ScheduleTerms
    historical_overrides: tuple[tuple[date, float], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.trade_id, str) or not self.trade_id.strip():
            raise ValueError("swap leg trade ID is required")
        if isinstance(self.leg_number, bool) or not isinstance(self.leg_number, int) or self.leg_number < 1:
            raise ValueError("swap leg number must be positive")
        currency = self.currency.upper() if isinstance(self.currency, str) else ""
        if len(currency) != 3 or not currency.isascii() or not currency.isalpha():
            raise ValueError("swap leg currency must be a three-letter code")
        if not isinstance(self.terms, ScheduleTerms):
            raise TypeError("resolved swap schedule terms are required")
        if self.terms.index_name is not None:
            convention = resolve_index(self.terms.index_name, override=self.terms.index_override)
            if convention.currency != currency:
                raise ValueError("swap leg currency does not match its configured index")
        overrides = tuple((day, float(rate)) for day, rate in self.historical_overrides)
        if (len({day for day, _ in overrides}) != len(overrides)
                or any(not isinstance(day, date) or not isfinite(rate)
                       for day, rate in overrides)):
            raise ValueError("historical fixing overrides must have unique dates and finite rates")
        object.__setattr__(self, "currency", currency)
        object.__setattr__(self, "historical_overrides", tuple(sorted(overrides)))


@dataclass(frozen=True)
class DatedSwapCouponValue:
    trade_id: str
    leg_number: int
    coupon_number: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    signed_amount: float
    signed_accrued_amount: float
    signed_npv: float
    settled: bool
    fixing_source: str
    discount_source_identity: str
    forward_source_identity: str
    coupon_rate: float
    accrual_fraction: float
    notional: float
    fixing_date: date | None
    fixing_value: float | None
    discount_factor: float | None
    currency: str
    overnight_fixing_dates: tuple[date, ...] = ()
    overnight_fixing_values: tuple[float, ...] = ()
    flow_type: str = "Interest"
    native_overnight_accrued_amount: float | None = None


def _discount(curve: DatedDiscountCurveInput, day: date) -> float:
    if day < curve.reference_date:
        raise ValueError("cannot discount before curve reference date")
    dates, dfs = zip(*curve.knots)
    if day > dates[-1] and not curve.extrapolation:
        raise ValueError("payment exceeds discount curve horizon")
    if day == dates[0]:
        return 1.0
    right = min(max(bisect_left(dates, day), 1), len(dates) - 1)
    left = right - 1
    fraction = (day - dates[left]).days / (dates[right] - dates[left]).days
    return exp(log(dfs[left]) + fraction * (log(dfs[right]) - log(dfs[left])))


def _fixed_amount_accrued(coupon, terms, asof: date) -> tuple[float, float, float, float]:
    def qd(day):
        return ql.Date(day.day, day.month, day.year)
    dc = day_counter(terms.coupon_day_count)
    fixed = ql.FixedRateCoupon(qd(coupon.payment_date), terms.notional, terms.fixed_rate,
                               dc, qd(coupon.accrual_start), qd(coupon.accrual_end))
    return (float(fixed.amount()), float(fixed.accruedAmount(qd(asof))),
            float(fixed.rate()), float(fixed.accrualPeriod()))


def _floating_day_count(value: str) -> str:
    name = day_counter(value).name()
    if name not in ("Actual/360", "Actual/365 (Fixed)", "Actual/Actual (ISDA)"):
        raise ValueError("unsupported floating coupon day count")
    return name


def _calendar_identity(terms: ScheduleTerms) -> tuple[str, ...]:
    """Keep each configured schedule and payment adjustment in its batch key."""
    return (
        terms.calendar, terms.convention, terms.term_convention, terms.rule,
        str(terms.end_of_month), str(terms.payment_lag), terms.payment_calendar,
        terms.payment_convention, str(terms.fixing_days),
        str(terms.notional_initial_exchange), str(terms.notional_final_exchange),
        str(terms.notional_payment_lag),
        terms.first_date.isoformat() if terms.first_date else "",
        terms.next_to_last_date.isoformat() if terms.next_to_last_date else "",
    )


@dataclass(frozen=True, slots=True)
class PreparedSwapLegGeometry:
    """Schedule compiled once from immutable, fully specified terms.

    Only the economic notional/rate/spread may vary at evaluation. All
    dates, calendars, leg type, payer and exchange policy remain bound to
    these source terms. The coupon tuple is not a caller-supplied argument.
    """

    terms: ScheduleTerms
    coupons: tuple[ScheduleCoupon, ...] = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.terms, ScheduleTerms):
            raise TypeError("prepared coupon geometry requires ScheduleTerms")
        terms = self.terms
        index = resolve_index(terms.index_name, override=terms.index_override) if terms.index_name else None
        if index is not None and index.overnight:
            terms = replace(terms, index_name=None, fixed_rate=0.0, index_override=None)
        object.__setattr__(self, "coupons", compile_schedule(terms))

    def require_matching_terms(self, terms: ScheduleTerms) -> None:
        original = self.terms
        if (terms.index_name != original.index_name or
                replace(terms, notional=original.notional, fixed_rate=original.fixed_rate,
                        spread=original.spread) != original):
            raise ValueError("prepared coupon geometry does not match leg schedule terms")


def evaluate_ore_swap_leg(
    leg: SwapLegInput, *, asof: date,
    global_fixings: Mapping[tuple[str, date], float],
    discount_curve: DatedDiscountCurveInput,
    projection_curves: Mapping[str, DatedDiscountCurveInput],
    today_fixing: str, coupon_numbers: Sequence[int] | None = None,
    include_settled_payment: bool = False,
    use_at_par_coupons_curves: bool,
    use_at_par_coupons_trades: bool,
    prepared_geometry: PreparedSwapLegGeometry | None = None,
    coupon_terms_by_number: Mapping[int, ScheduleTerms] | None = None,
    calendar_adjustments: tuple[CalendarAdjustment, ...] = (),
) -> tuple[DatedSwapCouponValue, ...]:
    """Value one resolved leg, optionally with coupon-specific economics.

    Varying notionals or rates must use the same bound geometry, index,
    fixing policy and curve context. One compatible native worker therefore
    handles the full floating batch rather than one process per economics.
    Principal exchanges continue to belong to the ordinary constant leg.
    """
    if not isinstance(leg, SwapLegInput):
        raise TypeError("resolved swap leg input required")
    terms = leg.terms
    if discount_curve.reference_date != asof or discount_curve.source_identity == "":
        raise ValueError("dated discount curve at valuation date is required")
    index = resolve_index(terms.index_name, override=terms.index_override) if terms.index_name else None
    if index is not None and index.currency != leg.currency:
        raise ValueError("swap leg currency does not match its index convention")
    projection_curve = projection_curves.get(terms.index_name) if index is not None else None
    if index is not None:
        # The bounded legacy ORE single-curve adapter does not provide an
        # explicit overnight forwarding role. Preserve that convention only
        # when the role is absent. Any explicitly supplied role, including an
        # overnight one, is authoritative and independently validated.
        if index.overnight and terms.index_name not in projection_curves:
            projection_curve = discount_curve
        if (not isinstance(projection_curve, DatedDiscountCurveInput)
                or projection_curve.reference_date != asof or not projection_curve.source_identity):
            raise ValueError(f"configured {terms.index_name} projection curve at valuation date is required")
    if prepared_geometry is None:
        prepared_geometry = PreparedSwapLegGeometry(terms)
    elif not isinstance(prepared_geometry, PreparedSwapLegGeometry):
        raise TypeError("prepared geometry must be resolved from schedule terms")
    else:
        prepared_geometry.require_matching_terms(terms)
    coupons = prepared_geometry.coupons
    selected = set(range(1, len(coupons) + 1)) if coupon_numbers is None else set(coupon_numbers)
    if any(type(n) is not int or n < 1 or n > len(coupons) for n in selected):
        raise ValueError("coupon number outside schedule")
    override = dict(leg.historical_overrides)
    index_name = terms.index_name
    history = {day: rate for (name, day), rate in global_fixings.items() if name == index_name}
    history.update(override)
    sign = -1 if terms.payer else 1
    selected_coupons = tuple(coupons[n - 1] for n in sorted(selected))
    if coupon_terms_by_number is None:
        selected_terms = (terms,) * len(selected_coupons)
    else:
        if not isinstance(coupon_terms_by_number, Mapping):
            raise TypeError("coupon-specific economics must map coupon numbers to ScheduleTerms")
        if (any(type(number) is not int for number in coupon_terms_by_number)
                or set(coupon_terms_by_number) != selected):
            raise ValueError("coupon-specific economics must cover exactly the selected coupons")
        if terms.notional_initial_exchange or terms.notional_final_exchange:
            raise ValueError("coupon-specific economics cannot alter leg principal exchanges")
        selected_terms = tuple(coupon_terms_by_number[coupon.number] for coupon in selected_coupons)
        for economic_terms in selected_terms:
            if not isinstance(economic_terms, ScheduleTerms):
                raise TypeError("coupon-specific economics require ScheduleTerms")
            prepared_geometry.require_matching_terms(economic_terms)
    evaluation_values = ()
    if index is not None:
        context = QuantLibCouponContext(
            asof=asof,
            historical_fixings=history,
            forward_flat_rate=None,
            discount_flat_rate=None,
            today_fixing=today_fixing,
            include_settled_payment=include_settled_payment,
            forward_curve=projection_curve,
            discount_curve=discount_curve,
            use_at_par_coupons_curves=use_at_par_coupons_curves,
            use_at_par_coupons_trades=use_at_par_coupons_trades,
            calendar_identity=_calendar_identity(terms),
            calendar_adjustments=calendar_adjustments,
        )
        if index.overnight:
            requests = tuple(HistoricalOvernightEvaluationRequest(
                HistoricalOvernightCashflow(
                    coupon.accrual_start, coupon.accrual_end, coupon.payment_date,
                    economic_terms.notional, economic_terms.spread,
                    _floating_day_count(terms.coupon_day_count),
                    index_name=index_name, fixing_days=terms.fixing_days,
                    index_override=terms.index_override), context)
                for coupon, economic_terms in zip(selected_coupons, selected_terms, strict=True))
            evaluation_values = evaluate_historical_overnight_batch(requests)
        else:
            requests = tuple(HistoricalIborEvaluationRequest(
                HistoricalIborCashflow(
                    index_name, coupon.accrual_start, coupon.accrual_end,
                    coupon.payment_date, economic_terms.notional,
                    _floating_day_count(terms.coupon_day_count), spread=economic_terms.spread,
                    fixing_days=terms.fixing_days, index_override=terms.index_override),
                context)
                for coupon, economic_terms in zip(selected_coupons, selected_terms, strict=True))
            evaluation_values = evaluate_historical_ibor_batch(requests)
    evaluated = iter(evaluation_values)
    result = []
    for coupon, economic_terms in zip(selected_coupons, selected_terms, strict=True):
        start, end, payment = coupon.accrual_start, coupon.accrual_end, coupon.payment_date
        settled = payment < asof or (payment == asof and not include_settled_payment)
        if index_name is None:
            raw_amount, raw_accrued, coupon_rate, accrual = _fixed_amount_accrued(coupon, economic_terms, asof)
            amount, accrued = sign * raw_amount, sign * raw_accrued
            df = None if settled else _discount(discount_curve, payment)
            npv = 0.0 if settled else amount * df
            fixing_date = fixing_value = None
            overnight_dates = overnight_values = ()
            flow_type = "Interest"
            native_accrued = None
            source = "fixed"
        elif index is not None and not index.overnight:
            value = next(evaluated)
            amount, npv = sign * value.amount, sign * value.npv
            accrued = sign * value.accrued_amount
            coupon_rate, accrual = value.coupon_rate, value.accrual_fraction
            fixing_date, fixing_value = value.fixing_date, value.fixing
            df = value.discount_factor
            overnight_dates = overnight_values = ()
            flow_type = "InterestProjected" if value.fixing_date > asof else "Interest"
            native_accrued = None
            source = "override" if value.fixing_date in override else (
                "global" if value.fixing_date in history else "projected")
        else:
            value = next(evaluated)
            amount, accrued, npv = sign * value.amount, sign * value.accrued_amount, sign * value.npv
            coupon_rate, accrual = value.coupon_rate, value.accrual_fraction
            fixing_date, fixing_value = value.fixing_date, value.fixing_value
            df = value.discount_factor
            overnight_dates, overnight_values = value.fixing_dates, value.index_fixings
            flow_type = "InterestProjected" if value.fixing_date > asof else "Interest"
            native_accrued = sign * value.quantlib_accrued_amount
            source = "override" if any(day in override for day in value.fixing_dates) else (
                "global" if any(day in history for day in value.fixing_dates) else "projected")
        forward_source = (projection_curve.source_identity
                          if index is not None and projection_curve is not None
                          else discount_curve.source_identity)
        result.append(DatedSwapCouponValue(
            trade_id=leg.trade_id, leg_number=leg.leg_number,
            coupon_number=coupon.number, accrual_start=start, accrual_end=end,
            payment_date=payment, signed_amount=amount, signed_accrued_amount=accrued,
            signed_npv=npv, settled=settled, fixing_source=source,
            discount_source_identity=discount_curve.source_identity,
            forward_source_identity=forward_source, coupon_rate=coupon_rate,
            accrual_fraction=accrual, notional=economic_terms.notional,
            fixing_date=fixing_date, fixing_value=fixing_value,
            discount_factor=df, currency=leg.currency,
            overnight_fixing_dates=overnight_dates,
            overnight_fixing_values=overnight_values, flow_type=flow_type,
            native_overnight_accrued_amount=native_accrued))
    if terms.notional_initial_exchange or terms.notional_final_exchange:
        initial_day, final_day = notional_exchange_payment_dates(terms, coupons)
        forward_identity = (projection_curve.source_identity
                            if projection_curve is not None else discount_curve.source_identity)
        principal_flows = []
        if initial_day is not None and 1 in selected:
            principal_flows.append((initial_day, -terms.notional, 0))
        if final_day is not None and len(coupons) in selected:
            principal_flows.append((final_day, terms.notional, len(coupons) + 1))
        for payment, raw_amount, number in principal_flows:
            settled = payment < asof or (payment == asof and not include_settled_payment)
            amount = sign * raw_amount
            df = None if settled else _discount(discount_curve, payment)
            result.append(DatedSwapCouponValue(
                trade_id=leg.trade_id, leg_number=leg.leg_number,
                coupon_number=number, accrual_start=payment, accrual_end=payment,
                payment_date=payment, signed_amount=amount, signed_accrued_amount=0.0,
                signed_npv=0.0 if settled else amount * df,
                settled=settled, fixing_source="notional-exchange",
                discount_source_identity=discount_curve.source_identity,
                forward_source_identity=forward_identity, coupon_rate=0.0,
                accrual_fraction=0.0, notional=terms.notional,
                fixing_date=None, fixing_value=None, discount_factor=df,
                currency=leg.currency, flow_type="Notional",
            ))
        result.sort(key=lambda row: (row.payment_date, row.coupon_number, row.flow_type))
    return tuple(result)
