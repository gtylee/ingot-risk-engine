"""Reusable valuation of bounded, same-currency tenor-basis swap quotes."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping
from math import isfinite, prod

import QuantLib as ql

from ingot.conventions.indices import IndexOverrideSpec, make_index, resolve_index
from ingot.market_builders.basis_cashflows import (
    CompoundedBasisCoupon,
    DiscountedCashflow,
    fair_compounded_basis_spread,
)
from ingot.market.ql_conventions import _period
from ingot.market_types import ResolvedTenorBasisConventionSpec
from ingot.market_builders.calibrated_coupon_ledgers import coupon_helper_legs_cashflows
from ingot.market_builders.rate_helper_cashflows import RateHelperCashflow, RateHelperCashflowGroup


def _resolved_tenor_basis(
    tenor: ql.Period,
    projection_pay: ql.YieldTermStructure | ql.YieldTermStructureHandle,
    projection_receive: ql.YieldTermStructure,
    discount: ql.YieldTermStructure,
    asof: ql.Date,
    terms: ResolvedTenorBasisConventionSpec,
    index_overrides: Mapping[str, IndexOverrideSpec],
):
    """Resolve configured compounded receive and pay legs.

    This supports explicitly resolved ORE conventions where the spread is on
    the receive leg and sits outside its compounded product. For overnight
    indices, each payment coupon compounds daily fixings over the configured
    payment frequency. Schedule calendars, fixing days, day counts, and roll
    rules come from the two resolved index definitions.
    """
    if (not terms.spread_on_receive or terms.include_spread
            or terms.subperiod_coupon_type.strip().lower() != "compounding"):
        raise ValueError("unsupported tenor-basis spread or subperiod convention")
    pay_definition = resolve_index(terms.pay_index)
    receive_definition = resolve_index(terms.receive_index)
    if pay_definition.currency != receive_definition.currency:
        raise ValueError("tenor-basis indices must be in the same currency")
    if pay_definition.overnight != receive_definition.overnight:
        raise ValueError("tenor-basis indices must both be term or both overnight")
    if pay_definition.overnight:
        return _resolved_overnight_tenor_basis(
            tenor, projection_pay, projection_receive, discount, asof, terms,
            index_overrides)
    receive_frequency = _period(terms.receive_frequency)
    if receive_frequency < ql.Period(receive_definition.tenor):
        raise ValueError("receive frequency is shorter than its configured index tenor")
    if any(curve.referenceDate() != asof for curve in (
            projection_pay, projection_receive, discount)):
        raise ValueError("tenor-basis curves must share the resolved as-of date")
    pay_index = make_index(
        terms.pay_index, forwarding_curve=projection_pay,
        override=index_overrides.get(terms.pay_index))
    receive_index = make_index(
        terms.receive_index, forwarding_curve=projection_receive,
        override=index_overrides.get(terms.receive_index))
    pay_calendar = pay_index.fixingCalendar()
    receive_calendar = receive_index.fixingCalendar()
    effective = pay_calendar.advance(
        pay_calendar.adjust(asof), pay_index.fixingDays(), ql.Days)
    termination = effective + tenor
    pay_schedule = ql.Schedule(
        effective, termination, pay_index.tenor(), pay_calendar,
        pay_index.businessDayConvention(), pay_index.businessDayConvention(),
        ql.DateGeneration.Backward, pay_index.endOfMonth())
    receive_schedule = ql.Schedule(
        effective, termination, receive_frequency, receive_calendar,
        receive_index.businessDayConvention(), receive_index.businessDayConvention(),
        ql.DateGeneration.Backward, receive_index.endOfMonth())
    pay_leg = ql.IborLeg(
        [1.0], pay_schedule, pay_index, pay_index.dayCounter(),
        pay_index.businessDayConvention(), [pay_index.fixingDays()], [1.0], [0.0],
        withIndexedCoupons=False)
    pay_cashflows = tuple(
        DiscountedCashflow(float(ql.as_floating_rate_coupon(cf).amount()),
                           float(discount.discount(cf.date())))
        for cf in pay_leg)
    receive_coupons = []
    receive_dates = []
    for i in range(len(receive_schedule) - 1):
        start, end = receive_schedule[i], receive_schedule[i + 1]
        subperiods = ql.Schedule(
            start, end, receive_index.tenor(), receive_calendar,
            receive_index.businessDayConvention(), receive_index.businessDayConvention(),
            ql.DateGeneration.Backward, False)
        rates, accruals = [], []
        for j in range(len(subperiods) - 1):
            period_start, period_end = subperiods[j], subperiods[j + 1]
            fixing_date = receive_index.fixingDate(period_start)
            rates.append(float(receive_index.fixing(fixing_date)))
            accruals.append(float(
                receive_index.dayCounter().yearFraction(period_start, period_end)))
        receive_dates.append((start, end, fixing_date))
        receive_coupons.append(CompoundedBasisCoupon(
            tuple(rates), tuple(accruals), float(discount.discount(end)),
            float(receive_index.dayCounter().yearFraction(start, end))))
    return pay_schedule[-1], pay_leg, pay_cashflows, receive_coupons, receive_dates


def _resolved_overnight_tenor_basis(
    tenor: ql.Period,
    projection_pay: ql.YieldTermStructure | ql.YieldTermStructureHandle,
    projection_receive: ql.YieldTermStructure,
    discount: ql.YieldTermStructure,
    asof: ql.Date,
    terms: ResolvedTenorBasisConventionSpec,
    index_overrides: Mapping[str, IndexOverrideSpec],
):
    """Resolve the native ORE two-overnight-leg, compounded tenor basis subset."""
    if (terms.include_spread or terms.subperiod_coupon_type.strip().casefold() != "compounding"
            or any(curve.referenceDate() != asof for curve in (
                projection_pay, projection_receive, discount))):
        raise ValueError("overnight tenor-basis roles or coupon convention are unsupported")
    pay_index = make_index(
        terms.pay_index, forwarding_curve=projection_pay,
        override=index_overrides.get(terms.pay_index))
    receive_index = make_index(
        terms.receive_index, forwarding_curve=projection_receive,
        override=index_overrides.get(terms.receive_index))
    if not isinstance(pay_index, ql.OvernightIndex) or not isinstance(receive_index, ql.OvernightIndex):
        raise ValueError("overnight tenor-basis convention does not resolve to overnight indices")
    pay_calendar = pay_index.fixingCalendar()
    receive_calendar = receive_index.fixingCalendar()
    effective = pay_calendar.advance(
        pay_calendar.adjust(asof), pay_index.fixingDays(), ql.Days)
    termination = effective + tenor

    def schedule(index: ql.OvernightIndex, frequency: str) -> ql.Schedule:
        calendar = index.fixingCalendar()
        return ql.Schedule(
            effective, termination, _period(frequency), calendar,
            index.businessDayConvention(), index.businessDayConvention(),
            ql.DateGeneration.Backward, index.endOfMonth())

    pay_schedule = schedule(pay_index, terms.pay_frequency)
    receive_schedule = schedule(receive_index, terms.receive_frequency)
    pay_leg = ql.OvernightLeg(
        [1.0], pay_schedule, pay_index, spreads=[0.0],
        telescopicValueDates=True, averagingMethod=ql.RateAveraging.Compound)
    receive_leg = ql.OvernightLeg(
        [1.0], receive_schedule, receive_index, spreads=[0.0],
        telescopicValueDates=True, averagingMethod=ql.RateAveraging.Compound)
    pay_cashflows = tuple(
        DiscountedCashflow(float(flow.amount()), float(discount.discount(flow.date())))
        for flow in pay_leg)
    receive_coupons = []
    receive_dates = []
    for flow in receive_leg:
        coupon = ql.as_overnight_indexed_coupon(flow)
        accrual = float(coupon.accrualPeriod())
        rate = float(coupon.rate())
        start, end = coupon.accrualStartDate(), coupon.accrualEndDate()
        fixing_dates = coupon.fixingDates()
        if not fixing_dates:
            raise ValueError("overnight coupon has no underlying fixing dates")
        receive_coupons.append(CompoundedBasisCoupon(
            (rate,), (accrual,), float(discount.discount(coupon.date())), accrual))
        receive_dates.append((start, end, fixing_dates[-1]))
    return pay_schedule[-1], pay_leg, pay_cashflows, tuple(receive_coupons), tuple(receive_dates)


def fair_overnight_tenor_basis_quote(
    tenor: ql.Period, projection_pay: ql.YieldTermStructure,
    projection_receive: ql.YieldTermStructure,
    discount: ql.YieldTermStructure, asof: ql.Date,
    terms: ResolvedTenorBasisConventionSpec,
    index_overrides: Mapping[str, IndexOverrideSpec],
) -> tuple[ql.Date, float]:
    """Price ORE's two compounded overnight legs and solve receive spread."""
    maturity, _, pay_cashflows, receive_coupons, _ = _resolved_tenor_basis(
        tenor, projection_pay, projection_receive, discount, asof, terms, index_overrides)
    spread_annuity = 0.0
    receive_value = 0.0
    for row in receive_coupons:
        product = 1.0
        for rate, accrual in zip(row.observation_rates, row.accrual_fractions):
            product *= 1.0 + rate * accrual
        receive_value += (product - 1.0) * row.discount_factor
        spread_annuity += row.spread_accrual_fraction * row.discount_factor
    if not isfinite(spread_annuity) or spread_annuity <= 0:
        raise ValueError("overnight basis spread annuity must be positive")
    fair = (sum(row.amount * row.discount_factor for row in pay_cashflows)
            - receive_value) / spread_annuity
    if not isfinite(fair):
        raise ValueError("overnight basis fair spread is not finite")
    return maturity, fair


@dataclass(frozen=True, slots=True)
class PreparedTenorBasisQuote:
    """One solver-local prepared instrument with fixed receive/discount terms.

    The pay projection is the only trial-dependent curve. Relinking its handle
    notifies the actual QL term coupons; no formula or schedule is substituted.
    Keep this object within the source valuation-date/QL-settings scope used to
    prepare it. Dependencies and fixing history must not change mid-bootstrap.
    """
    maturity: ql.Date
    asof: ql.Date
    _at_par_coupons: bool
    _pay_handle: ql.RelinkableYieldTermStructureHandle
    _pay_leg: tuple
    _pay_discounts: tuple[float, ...]
    _receive: tuple[CompoundedBasisCoupon, ...]

    def implied_quote(self, projection_pay: ql.YieldTermStructure) -> float:
        if (ql.Settings.instance().evaluationDate != self.asof
                or ql.IborCoupon.usingAtParCoupons() != self._at_par_coupons):
            raise ValueError("prepared tenor-basis QuantLib valuation scope changed")
        if projection_pay.referenceDate() != self.asof:
            raise ValueError("tenor-basis trial curve differs from prepared as-of date")
        self._pay_handle.linkTo(projection_pay)
        payments = tuple(DiscountedCashflow(float(ql.as_floating_rate_coupon(cf).amount()), df)
                         for cf, df in zip(self._pay_leg, self._pay_discounts))
        return fair_compounded_basis_spread(payments, self._receive)


def prepare_tenor_basis_quote(
    tenor: ql.Period, projection_pay: ql.YieldTermStructure,
    projection_receive: ql.YieldTermStructure, discount: ql.YieldTermStructure,
    asof: ql.Date, terms: ResolvedTenorBasisConventionSpec,
    index_overrides: Mapping[str, IndexOverrideSpec],
) -> PreparedTenorBasisQuote:
    """Resolve immutable schedule and receive-side values once per root solve."""
    if ql.Settings.instance().evaluationDate != asof:
        raise ValueError("prepared tenor-basis QuantLib valuation date differs from as-of")
    at_par = ql.IborCoupon.usingAtParCoupons()
    handle = ql.RelinkableYieldTermStructureHandle(projection_pay)
    maturity, pay_leg, payments, receive, _ = _resolved_tenor_basis(
        tenor, handle, projection_receive, discount, asof, terms, index_overrides)
    return PreparedTenorBasisQuote(maturity, asof, at_par, handle, tuple(pay_leg),
        tuple(row.discount_factor for row in payments), tuple(receive))


def fair_tenor_basis_quote(
    tenor: ql.Period, projection_pay: ql.YieldTermStructure,
    projection_receive: ql.YieldTermStructure, discount: ql.YieldTermStructure,
    asof: ql.Date, terms: ResolvedTenorBasisConventionSpec,
    index_overrides: Mapping[str, IndexOverrideSpec],
) -> tuple[ql.Date, float]:
    """Return maturity and fair spread for configured compounded receive leg."""
    maturity, _, payments, receive, _ = _resolved_tenor_basis(
        tenor, projection_pay, projection_receive, discount, asof, terms, index_overrides)
    return maturity, fair_compounded_basis_spread(payments, receive)


def tenor_basis_helper_cashflows(
    curve_id: str, quote_key: str, quote: float, tenor: ql.Period,
    projection_pay: ql.YieldTermStructure, projection_receive: ql.YieldTermStructure,
    discount: ql.YieldTermStructure, asof: ql.Date,
    terms: ResolvedTenorBasisConventionSpec,
    index_overrides: Mapping[str, IndexOverrideSpec],
) -> RateHelperCashflowGroup:
    """Snapshot the calibrated instrument's actual compounded receive coupons.

    Native ORE reports the last underlying fixing date, aggregate compounded
    fixing rate, and the separately added spread for its subperiod coupon.
    """
    maturity, pay_leg, _, receive, dates = _resolved_tenor_basis(
        tenor, projection_pay, projection_receive, discount, asof, terms, index_overrides)
    currency = resolve_index(terms.pay_index).currency
    rows = []
    for number, (coupon, (start, end, fixing)) in enumerate(zip(receive, dates), 1):
        accrual = coupon.spread_accrual_fraction
        index_rate = (prod(1. + r * a for r, a in zip(
            coupon.observation_rates, coupon.accrual_fractions)) - 1.) / accrual
        rate = index_rate + quote
        rows.append(RateHelperCashflow(
            0, number, end.to_date(), currency, rate * accrual * 1e6,
            coupon.discount_factor, "InterestProjected" if fixing > asof else "Interest",
            rate, accrual, start.to_date(), end.to_date(), 0.,
            fixing.to_date(), index_rate, 1e6))
    # The generic coupon ledger provides the native actual paid term leg.
    pay = coupon_helper_legs_cashflows(
        curve_id, "Tenor Basis Swap", quote_key, maturity.to_date(), asof=asof,
        currency=currency, discount=discount, signed_legs=((-1., pay_leg),))
    from dataclasses import replace
    rows.extend(replace(row, leg_no=1) for row in pay.cashflows)
    return RateHelperCashflowGroup(curve_id, "Tenor Basis Swap", currency,
                                  ((currency, 1.),), quote_key, maturity.to_date(), tuple(rows))


__all__ = ["fair_tenor_basis_quote", "tenor_basis_helper_cashflows",
           "PreparedTenorBasisQuote", "prepare_tenor_basis_quote",
           "fair_overnight_tenor_basis_quote"]
