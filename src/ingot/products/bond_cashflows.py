"""Compile coupon geometry and principal ledger without reimplementing coupons.

The resolved schedule is shared by fixed, floating, stepped and mixed-segment
bonds. Cashflow amounts and index fixings remain owned by the same coupon
evaluator as swaps. Grouping each compatible leg preserves native schedule
geometry, coupon economics and a single isolated native worker per context.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import date
from math import fsum

import QuantLib as ql

from ingot.cashflows.ore_swap import (
    DatedSwapCouponValue, PreparedSwapLegGeometry, SwapLegInput, evaluate_ore_swap_leg,
)
from ingot.cashflows.schedules import (
    ScheduleCoupon, ScheduleTerms, _calendar, _convention, _ql_date, _pydate,
)
from ingot.conventions.daycounts import day_counter
from ingot.products.bond_terms import BondContract
from ingot.products.principal_schedule import PrincipalRepayment, PrincipalSchedule, same_face


@dataclass(frozen=True, slots=True)
class BondCouponPlan:
    leg_number: int
    coupon: ScheduleCoupon
    terms: ScheduleTerms
    ex_coupon_date: date | None


@dataclass(frozen=True, slots=True)
class CompiledBondCashflows:
    coupons: tuple[BondCouponPlan, ...]
    principal: PrincipalSchedule
    maturity: date
    geometries: tuple[PreparedSwapLegGeometry, ...]


@dataclass(frozen=True, slots=True)
class ValuedBondCoupon:
    plan: BondCouponPlan
    value: DatedSwapCouponValue


def compile_bond_cashflows(contract: BondContract) -> CompiledBondCashflows:
    """Resolve dated coupon balances, steps and principal payments explicitly.

    The coupon schedule is compiled first. In native ORE's joined QL Bond,
    reductions in face appear on the preceding coupon's payment date.
    Enforce that exact relationship for explicit repayments; arbitrary
    intraperiod paydowns or zero-coupon amortisation are not silently priced.
    """
    legs = contract.resolved_coupon_legs
    geometries = tuple(PreparedSwapLegGeometry(leg.terms) for leg in legs)
    schedules = tuple(item.coupons for item in geometries)
    geometry = tuple(coupon for schedule in schedules for coupon in schedule)
    if geometry:
        for left, right in zip(geometry, geometry[1:]):
            if left.accrual_end != right.accrual_start:
                raise ValueError("adjusted bond coupon periods must be contiguous")
            if left.payment_date >= right.payment_date:
                raise ValueError("bond coupon payment dates must be strictly increasing")
        effective, maturity = geometry[-1].accrual_end, geometry[-1].payment_date
    else:
        effective = contract.maturity_date
        maturity = _pydate(_calendar(contract.settlement_calendar).adjust(
            _ql_date(effective), _convention(contract.redemption_convention)))
    principal = contract.principal_schedule or PrincipalSchedule(contract.face_amount, (
        PrincipalRepayment(effective, maturity, contract.face_amount, contract.redemption_per100),))
    last = principal.repayments[-1]
    if (last.effective_date, last.payment_date) != (effective, maturity):
        raise ValueError("principal must fully retire at final bond coupon/payment maturity")
    boundaries = {coupon.accrual_end: coupon.payment_date for coupon in geometry}
    if geometry:
        if any(boundaries.get(row.effective_date) != row.payment_date
               for row in principal.repayments):
            raise ValueError("principal reductions must match coupon accrual end and payment date")
    elif len(principal.repayments) != 1:
        raise ValueError("zero-coupon amortisation is unsupported")
    plans = []
    for leg_number, (leg, coupons) in enumerate(zip(legs, schedules), 1):
        starts = {coupon.accrual_start for coupon in coupons}
        changes = {step.effective_date: step.value for step in leg.rate_steps}
        if not changes.keys() <= starts:
            raise ValueError("rate steps must align with adjusted coupon accrual starts")
        if not same_face(leg.terms.notional, principal.coupon_balance(coupons[0].accrual_start)):
            raise ValueError("bond leg opening notional must equal its principal balance")
        rate = leg.terms.fixed_rate if leg.terms.fixed_rate is not None else leg.terms.spread
        for coupon in coupons:
            rate = changes.get(coupon.accrual_start, rate)
            face = principal.coupon_balance(coupon.accrual_start)
            if face <= 0:
                raise ValueError("coupon cannot accrue on retired principal")
            terms = (replace(leg.terms, notional=face, fixed_rate=rate)
                     if leg.terms.fixed_rate is not None
                     else replace(leg.terms, notional=face, spread=rate))
            ex_date = (contract.ex_coupon_terms.date_for_payment(coupon.payment_date)
                       if contract.ex_coupon_terms else None)
            if ex_date is not None and not coupon.accrual_start <= ex_date < coupon.payment_date:
                raise ValueError("ex-coupon date must fall within its coupon window")
            plans.append(BondCouponPlan(leg_number, coupon, terms, ex_date))
    return CompiledBondCashflows(tuple(plans), principal, maturity, geometries)


def value_bond_coupons(contract, compiled, market, reference, projections, today_fixing,
                       include_reference_date_flows, use_at_par_coupons_curves,
                       use_at_par_coupons_trades) -> tuple[ValuedBondCoupon, ...]:
    groups = defaultdict(list)
    for plan in compiled.coupons:
        payment = plan.coupon.payment_date
        if payment > market.asof or (payment == market.asof and include_reference_date_flows):
            groups[plan.leg_number].append(plan)
    values = []
    for leg_number, plans in groups.items():
        selected = {plan.coupon.number: plan for plan in plans}
        geometry = compiled.geometries[leg_number - 1]
        rows = evaluate_ore_swap_leg(
            SwapLegInput(contract.trade_id, leg_number, contract.currency, geometry.terms),
            asof=market.asof, global_fixings=market.fixings, discount_curve=reference,
            projection_curves=projections, today_fixing=today_fixing,
            coupon_numbers=tuple(selected), include_settled_payment=include_reference_date_flows,
            use_at_par_coupons_curves=use_at_par_coupons_curves,
            use_at_par_coupons_trades=use_at_par_coupons_trades,
            prepared_geometry=geometry,
            coupon_terms_by_number={number: plan.terms for number, plan in selected.items()})
        values.extend(ValuedBondCoupon(selected[row.coupon_number], row) for row in rows)
    return tuple(sorted(values, key=lambda row: (row.plan.leg_number, row.value.coupon_number)))


def accrued_bond_interest(rows: tuple[ValuedBondCoupon, ...], settlement: date) -> float:
    """Native full coupon-rate accrued interest, including negative ex-coupon.

    Reuse the resolved full coupon rate; future settlement must not demand
    a new historical fixing. QuantLib supplies the signed accrued convention.
    """
    eligible = [row for row in rows if row.value.payment_date > settlement]
    if not eligible:
        return 0.0
    next_payment = min(row.value.payment_date for row in eligible)
    return fsum(float(ql.FixedRateCoupon(
        _ql_date(row.value.payment_date), row.value.notional, row.value.coupon_rate,
        day_counter(row.plan.terms.coupon_day_count),
        _ql_date(row.value.accrual_start), _ql_date(row.value.accrual_end),
        ql.Date(), ql.Date(), _ql_date(row.plan.ex_coupon_date) if row.plan.ex_coupon_date else ql.Date(),
    ).accruedAmount(_ql_date(settlement))) for row in eligible
        if row.value.payment_date == next_payment)
