"""Deterministic non-credit ORE-style bond forward valuation.

ORE's DiscountingForwardBondEngine uses the contract maturity to select
entitled cashflows; rolling bond settlement determines accrued interest and
physical payoff discounting. These dates are deliberately separate.
"""
from __future__ import annotations

from collections.abc import Mapping
from math import fsum, isfinite

import QuantLib as ql

from ingot.cashflows.schedules import _calendar, _pydate, _ql_date
from ingot.conventions.daycounts import day_counter
from ingot.domain.validation import _positive
from ingot.market.native_inputs import MarketInputs
from ingot.products.bond import _df, _discount_curve, _selected_curve, price_bond
from ingot.products.bond_cashflows import compile_bond_cashflows
from ingot.products.bond_forward_terms import BondForwardContract, BondForwardPayoff, BondForwardPrice


def _delivery_accrued(bond, compiled, cashflows, settlement):
    """Accrue the resolved full coupon rate with QuantLib's dated convention.

    Do not roll today's market/fixing date forward merely to value accrued
    interest on a future delivery. The cash bond already resolved every
    historical/forecast IBOR coupon rate on the actual market date.
    """
    rows = {row.payment_date: row for row in cashflows if row.coupon_rate is not None}
    candidates = [plan for plan in compiled.coupons if plan.coupon.payment_date > settlement]
    if not candidates:
        return 0.0
    plan = candidates[0]
    coupon = plan.coupon
    native = ql.FixedRateCoupon(
        _ql_date(coupon.payment_date), plan.terms.notional,
        rows[coupon.payment_date].coupon_rate, day_counter(plan.terms.coupon_day_count),
        _ql_date(coupon.accrual_start), _ql_date(coupon.accrual_end),
    )
    return bond.holdings * float(native.accruedAmount(_ql_date(settlement)))


def price_bond_forward(
    contract: BondForwardContract,
    market: MarketInputs,
    *,
    projection_curve_ids: Mapping[str, str] | None = None,
    security_spread: float = 0.0,
    spread_on_income_curve: bool = False,
    today_fixing: str = "historical",
    use_at_par_coupons_curves: bool = True,
    use_at_par_coupons_trades: bool = True,
) -> BondForwardPrice:
    """ORE-style forward: remove coupons/principal paid by maturity, then finance.

    Entitled PV comes from the cash bond's reference curve (including its
    security spread), divided by the income curve discount at maturity.
    Coupon/principal flows on maturity are excluded. The resulting dirty
    amount is compared with the dirty strike and discounted separately to
    the physical delivery or cash settlement date. No past-maturity fixing,
    credit survival, treasury lock or conversion option is inferred.
    """
    if type(contract) is not BondForwardContract or not isinstance(market, MarketInputs):
        raise TypeError("BondForwardContract and MarketInputs required")
    bond = contract.bond
    if not bond.issue_date <= market.asof < contract.forward_maturity:
        raise ValueError("bond forward requires an issued bond and pre-maturity valuation")
    bond_price = price_bond(
        contract=bond, market=market, projection_curve_ids=projection_curve_ids,
        security_spread=security_spread, spread_on_income_curve=spread_on_income_curve,
        today_fixing=today_fixing, include_reference_date_flows=False,
        use_at_par_coupons_curves=use_at_par_coupons_curves,
        use_at_par_coupons_trades=use_at_par_coupons_trades,
    )
    compiled = compile_bond_cashflows(bond)
    delivery = _pydate(_calendar(bond.settlement_calendar).advance(
        _ql_date(contract.forward_maturity), bond.settlement_days, ql.Days))
    if delivery >= compiled.maturity:
        raise ValueError("underlying bond must have outstanding face on forward delivery")
    effective_face = bond.holdings * compiled.principal.outstanding_balance(delivery)
    _positive(effective_face, "effective face at delivery")
    carry = tuple(row for row in bond_price.cashflows
                  if row.payment_date <= contract.forward_maturity)
    entitled = tuple(row for row in bond_price.cashflows
                     if row.payment_date > contract.forward_maturity)
    income = _selected_curve(market, bond.income_curve_id, bond.currency)
    income_curve = _discount_curve(income, security_spread if spread_on_income_curve else 0.0)
    settlement_discount = _selected_curve(market, contract.discount_curve_id, bond.currency)
    payoff_curve = _discount_curve(settlement_discount, 0.0)
    accrued = _delivery_accrued(bond, compiled, entitled, delivery)
    dirty_forward = fsum(row.signed_npv for row in entitled) / _df(income_curve, contract.forward_maturity)
    strike = contract.strike if contract.strike_unit == "amount" else effective_face * contract.strike / 100.0
    dirty_strike = strike + (accrued if contract.price_basis == "clean" else 0.0)
    payoff_date = delivery if contract.settlement_type == "Physical" else contract.cash_settlement_date
    direction = 1.0 if contract.long_in_forward else -1.0
    payoff = direction * (dirty_forward - dirty_strike)
    df = _df(payoff_curve, payoff_date)
    flows = [BondForwardPayoff(payoff_date, "ForwardPayoff", payoff, df, payoff * df)]
    if contract.compensation_amount and contract.compensation_date > market.asof:
        df = _df(payoff_curve, contract.compensation_date)
        amount = -direction * contract.compensation_amount
        flows.append(BondForwardPayoff(contract.compensation_date, "CompensationPayment", amount, df, amount * df))
    npv = fsum(row.signed_npv for row in flows)
    if not all(isfinite(value) for value in (accrued, dirty_forward, dirty_strike, npv)):
        raise ValueError("bond forward amounts must be finite")
    return BondForwardPrice(
        trade_id=contract.trade_id, security_id=bond.security_id, currency=bond.currency,
        asof=market.asof, forward_maturity=contract.forward_maturity,
        bond_delivery_date=delivery, payoff_date=payoff_date,
        effective_face_at_delivery=effective_face, dirty_forward_amount=dirty_forward,
        clean_forward_amount=dirty_forward - accrued, accrued_amount_at_delivery=accrued,
        dirty_strike_amount=dirty_strike, carry_cashflows=carry, entitled_cashflows=entitled,
        carry_npv=fsum(row.signed_npv for row in carry), signed_npv=npv,
        cashflows=tuple(sorted(flows, key=lambda row: row.payment_date)),
        reference_curve_identity=bond_price.reference_curve_identity,
        income_curve_identity=income.source_identity,
        forward_discount_curve_identity=settlement_discount.source_identity,
        projection_curve_identities=bond_price.projection_curve_identities,
        security_spread=security_spread, spread_on_income_curve=spread_on_income_curve,
    )


__all__ = ["price_bond_forward"]
