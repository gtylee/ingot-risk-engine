"""One delivery geometry for deterministic and exact-event bond forwards."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import QuantLib as ql

from ingot.cashflows.schedules import _calendar, _pydate, _ql_date
from ingot.conventions.daycounts import day_counter
from ingot.domain.validation import _finite, _positive
from ingot.products.bond_cashflows import BondCouponPlan, CompiledBondCashflows
from ingot.products.bond_forward_terms import BondForwardContract


@dataclass(frozen=True, slots=True)
class BondForwardGeometry:
    """Distinct entitlement, rolling bond delivery and payoff clocks.

    Outstanding face and strike include the number of securities once;
    accrued is separately resolved from the applicable full coupon rate.
    """

    forward_maturity: date
    delivery_date: date
    payoff_date: date
    effective_face_at_delivery: float
    strike_amount: float
    accrued_coupon_plan: BondCouponPlan | None
    direction: float


def resolve_bond_forward_geometry(
    contract: BondForwardContract, compiled: CompiledBondCashflows,
) -> BondForwardGeometry:
    """Resolve native delivery/strike geometry without touching market data."""
    bond = contract.bond
    delivery = _pydate(_calendar(bond.settlement_calendar).advance(
        _ql_date(contract.forward_maturity), bond.settlement_days, ql.Days))
    if delivery >= compiled.maturity:
        raise ValueError("underlying bond must have outstanding face on forward delivery")
    face = bond.holdings * compiled.principal.outstanding_balance(delivery)
    _positive(face, "effective face at delivery")
    strike = contract.strike if contract.strike_unit == "amount" else face * contract.strike / 100.0
    _positive(strike, "forward strike amount")
    accrual = next((plan for plan in compiled.coupons if plan.coupon.payment_date > delivery), None)
    payoff = delivery if contract.settlement_type == "Physical" else contract.cash_settlement_date
    assert payoff is not None
    return BondForwardGeometry(
        forward_maturity=contract.forward_maturity, delivery_date=delivery, payoff_date=payoff,
        effective_face_at_delivery=face, strike_amount=strike,
        accrued_coupon_plan=accrual, direction=1.0 if contract.long_in_forward else -1.0)


def resolved_coupon_at_rate(plan: BondCouponPlan, rate: float) -> ql.FixedRateCoupon:
    """Value/accrue a full resolved coupon rate with adjusted bond geometry."""
    _finite(rate, "resolved bond coupon rate")
    coupon = plan.coupon
    return ql.FixedRateCoupon(
        _ql_date(coupon.payment_date), plan.terms.notional, rate,
        day_counter(plan.terms.coupon_day_count),
        _ql_date(coupon.accrual_start), _ql_date(coupon.accrual_end))


def delivery_accrued_amount(
    geometry: BondForwardGeometry, *, holdings: float, coupon_rate: float | None,
) -> float:
    """Accrue from resolved full rate, never roll the historical fixing state."""
    if geometry.accrued_coupon_plan is None:
        return 0.0
    if coupon_rate is None:
        raise ValueError("delivery accrued requires the full resolved coupon rate")
    coupon = resolved_coupon_at_rate(geometry.accrued_coupon_plan, coupon_rate)
    result = holdings * float(coupon.accruedAmount(_ql_date(geometry.delivery_date)))
    _finite(result, "delivery accrued")
    return result


__all__ = ["BondForwardGeometry", "resolve_bond_forward_geometry",
           "resolved_coupon_at_rate", "delivery_accrued_amount"]
