"""Reusable valuation of bounded, same-currency tenor-basis swap quotes."""
from __future__ import annotations

from typing import Mapping

import QuantLib as ql

from ingot.conventions.indices import IndexOverrideSpec, make_index, resolve_index
from ingot.market_builders.basis_cashflows import (
    CompoundedBasisCoupon,
    DiscountedCashflow,
    fair_compounded_basis_spread,
)
from ingot.market.ql_conventions import _period
from ingot.market_types import ResolvedTenorBasisConventionSpec


def fair_tenor_basis_quote(
    tenor: ql.Period,
    projection_pay: ql.YieldTermStructure,
    projection_receive: ql.YieldTermStructure,
    discount: ql.YieldTermStructure,
    asof: ql.Date,
    terms: ResolvedTenorBasisConventionSpec,
    index_overrides: Mapping[str, IndexOverrideSpec],
) -> tuple[ql.Date, float]:
    """Return maturity and fair spread for configured compounded receive leg.

    This supports the explicitly resolved ORE convention subset where the
    spread is on the receive leg, is outside the compounded floating product,
    and the receive leg compounds its shorter index over its payment frequency.
    Schedule calendars, fixing days, day counts, and roll rules come from the
    two resolved index definitions.
    """
    if (not terms.spread_on_receive or terms.include_spread
            or terms.subperiod_coupon_type.strip().lower() != "compounding"):
        raise ValueError("unsupported tenor-basis spread or subperiod convention")
    pay_definition = resolve_index(terms.pay_index)
    receive_definition = resolve_index(terms.receive_index)
    if (pay_definition.currency != receive_definition.currency
            or pay_definition.overnight or receive_definition.overnight):
        raise ValueError("tenor-basis indices must be same-currency term indices")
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
        receive_coupons.append(CompoundedBasisCoupon(
            tuple(rates), tuple(accruals), float(discount.discount(end)),
            float(receive_index.dayCounter().yearFraction(start, end))))
    spread = fair_compounded_basis_spread(pay_cashflows, receive_coupons)
    return pay_schedule[-1], spread


__all__ = ["fair_tenor_basis_quote"]
