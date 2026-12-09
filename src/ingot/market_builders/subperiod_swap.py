"""Resolved ORE SubPeriodsSwap coupon geometry and scalar par pricing."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, prod

import QuantLib as ql

from ingot.cashflows.amounts import simple_forward_from_discounts
from ingot.conventions.indices import make_index, resolve_index
from ingot.errors import UnsupportedInputError
from ingot.market.ql_conventions import _bday, _day_counter, _source_calendar
from ingot.market_builders.rate_helper_cashflows import RateHelperCashflow, RateHelperCashflowGroup
from ingot.market_builders.term_helper import fixed_frequency


@dataclass(frozen=True, slots=True)
class SubperiodObservation:
    fixing: ql.Date
    value: ql.Date
    maturity: ql.Date
    index_accrual: float
    coupon_accrual: float

    def contribution(self, projection):
        rate = simple_forward_from_discounts(
            projection.discount(self.value), projection.discount(self.maturity), self.index_accrual)
        return rate * self.coupon_accrual


@dataclass(frozen=True, slots=True)
class SubperiodSwapCoupon:
    payment: ql.Date
    start: ql.Date
    end: ql.Date
    accrual: float
    observations: tuple[SubperiodObservation, ...]
    fixing_end: ql.Date

    def amount(self, projection, coupon_type):
        values = tuple(observation.contribution(projection) for observation in self.observations)
        if coupon_type == "Averaging":
            return sum(values)
        return prod(1.0 + value for value in values) - 1.0


@dataclass(frozen=True, slots=True)
class PreparedSubperiodSwap:
    """Exact QL conventions, immutable coupon/observation schedule for a solve."""

    asof: ql.Date
    currency: str
    coupon_type: str
    pillar: ql.Date
    fixed: tuple[tuple[ql.Date, ql.Date, ql.Date, float], ...]
    floating: tuple[SubperiodSwapCoupon, ...]

    def pillarDate(self):
        return self.pillar

    def implied_quote(self, projection, discount) -> float:
        if projection.referenceDate() != self.asof or discount.referenceDate() != self.asof:
            raise ValueError("subperiod swap curve clocks differ from prepared as-of")
        annuity = sum(accrual * discount.discount(payment) for payment, _, _, accrual in self.fixed)
        pv = sum(coupon.amount(projection, self.coupon_type) * discount.discount(coupon.payment)
                 for coupon in self.floating)
        if not isfinite(annuity) or annuity <= 0 or not isfinite(pv):
            raise ArithmeticError("subperiod swap par pricing is nonfinite")
        return pv / annuity

    def cashflows(self, curve_id, key, quote, projection, discount):
        rows = []
        for number, (pay, start, end, accrual) in enumerate(self.fixed, 1):
            rows.append(RateHelperCashflow(
                0, number, pay.to_date(), self.currency, quote * accrual * 1e6,
                float(discount.discount(pay)), "Interest", quote, accrual,
                start.to_date(), end.to_date(), 0., None, None, 1e6,
            ))
        for number, coupon in enumerate(self.floating, 1):
            amount = coupon.amount(projection, self.coupon_type)
            fixing = coupon.observations[-1].fixing
            rate = amount / coupon.accrual
            rows.append(RateHelperCashflow(
                1, number, coupon.payment.to_date(), self.currency, -amount * 1e6,
                float(discount.discount(coupon.payment)),
                "InterestProjected" if fixing > self.asof else "Interest",
                rate, coupon.accrual, coupon.start.to_date(), coupon.end.to_date(), 0.,
                fixing.to_date(), rate, 1e6,
            ))
        return RateHelperCashflowGroup(
            curve_id, "Subperiod Swap", self.currency, ((self.currency, 1.0),),
            key, self.pillar.to_date(), tuple(rows),
        )


def _float_coupon(index, asof, start, end) -> SubperiodSwapCoupon:
    calendar, convention = index.fixingCalendar(), index.businessDayConvention()
    schedule = ql.Schedule(start, end, index.tenor(), calendar, convention,
                           convention, ql.DateGeneration.Backward, False)
    day_counter = index.dayCounter()
    observations = []
    for value, end_value in zip(tuple(schedule)[:-1], tuple(schedule)[1:]):
        fixing = value if index.fixingDays() == 0 else index.fixingDate(value)
        # ORE's source curve calibration forecasts today's fixing, even
        # when the source fixing file later loads a conflicting today value.
        # Never consume ambient IndexManager history; earlier needed
        # historical values remain unsupported by this helper.
        if fixing < asof:
            raise UnsupportedInputError("subperiod swap helper requires explicitly bound earlier historical fixing")
        actual_value = index.valueDate(fixing)
        maturity = index.maturityDate(actual_value)
        accrual = float(day_counter.yearFraction(actual_value, maturity))
        weight = float(day_counter.yearFraction(value, end_value))
        if accrual <= 0 or weight <= 0:
            raise UnsupportedInputError("subperiod swap observation has degenerate accrual geometry")
        observations.append(SubperiodObservation(fixing, actual_value, maturity, accrual, weight))
    accrual = float(day_counter.yearFraction(start, end))
    if not observations or accrual <= 0:
        raise UnsupportedInputError("subperiod swap coupon is degenerate")
    fixing_end = index.maturityDate(schedule[len(schedule)-2])
    return SubperiodSwapCoupon(calendar.adjust(end, convention), start, end,
                               accrual, tuple(observations), fixing_end)


def prepare_subperiod_swap(asof, tenor, terms, index_overrides, *, pillar_choice):
    """ORE SubPeriodsSwapHelper/Swap/SubPeriodsCoupon1 schedule semantics."""
    if not terms.float_frequency or terms.subperiod_coupon_type not in {"Averaging", "Compounding"}:
        raise UnsupportedInputError("subperiod swap requires explicit supported coupon frequency/type")
    definition = resolve_index(terms.index_name)
    if definition.overnight:
        raise UnsupportedInputError("subperiod term swap requires explicit term index")
    index = make_index(definition.name, override=index_overrides.get(definition.name))
    calendar, convention = index.fixingCalendar(), index.businessDayConvention()
    effective = calendar.advance(calendar.adjust(asof), index.fixingDays(), ql.Days)
    termination = effective + tenor
    fixed_calendar = _source_calendar(terms.fixed_calendar, fallback=calendar)
    fixed_convention = _bday(terms.fixed_convention) if terms.fixed_convention else convention
    fixed_schedule = ql.Schedule(
        effective, termination, ql.Period(fixed_frequency(terms.fixed_frequency)), fixed_calendar,
        fixed_convention, fixed_convention, ql.DateGeneration.Backward, False,
    )
    fixed_leg = ql.FixedRateLeg(
        fixed_schedule, _day_counter(terms.fixed_day_counter), [1.], [1.], fixed_convention)
    fixed = tuple((cf.date(), cf.accrualStartDate(), cf.accrualEndDate(), float(cf.accrualPeriod()))
                  for cf in (ql.as_coupon(flow) for flow in fixed_leg))
    float_schedule = ql.Schedule(
        effective, termination, ql.Period(fixed_frequency(terms.float_frequency)), calendar,
        convention, convention, ql.DateGeneration.Backward, False,
    )
    floating = []
    start = float_schedule[0]
    for end in tuple(float_schedule)[1:]:
        try:
            coupon = _float_coupon(index, asof, start, end)
        except RuntimeError:
            # Native joins an unresolvable short schedule to the next
            # payment period. Refuse a silently dropped terminal period.
            if end == float_schedule[-1]:
                raise UnsupportedInputError("terminal subperiod swap coupon schedule is degenerate")
            continue
        floating.append(coupon)
        start = end
    if not fixed or not floating:
        raise UnsupportedInputError("subperiod swap requires two nonempty legs")
    if any(row[1] < asof for row in fixed) or any(coupon.start < asof for coupon in floating):
        raise UnsupportedInputError("subperiod swap helper cannot represent pre-asof accrued coupon")
    maturity = max(*(row[0] for row in fixed), *(coupon.payment for coupon in floating))
    latest = max(maturity, *(row[2] for row in fixed), *(coupon.end for coupon in floating),
                 *(coupon.fixing_end for coupon in floating))
    pillar = latest if pillar_choice == "LastRelevantDate" else maturity
    # Sequential log-linear calibration is valid only if this instrument
    # does not depend on interpolation beyond its selected pillar.
    if (pillar < latest or any(obs.maturity > pillar for coupon in floating for obs in coupon.observations)):
        raise UnsupportedInputError("subperiod swap requires global solver for off-pillar fixing geometry")
    return PreparedSubperiodSwap(asof, definition.currency, terms.subperiod_coupon_type,
                                 pillar, fixed, tuple(floating))
