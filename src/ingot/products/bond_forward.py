"""Deterministic non-credit ORE-style bond forward valuation.

ORE's DiscountingForwardBondEngine uses the contract maturity to select
entitled cashflows; rolling bond settlement determines accrued interest and
physical payoff discounting. These dates are deliberately separate.
"""
from __future__ import annotations

from collections.abc import Mapping
from math import fsum, isfinite

from ingot.market.native_inputs import MarketInputs
from ingot.products.bond import _df, _discount_curve, _selected_curve, price_bond
from ingot.products.bond_cashflows import compile_bond_cashflows
from ingot.products.bond_forward_geometry import resolve_bond_forward_geometry, delivery_accrued_amount
from ingot.products.bond_forward_terms import BondForwardContract, BondForwardPayoff, BondForwardPrice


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
    geometry = resolve_bond_forward_geometry(contract, compiled)
    carry = tuple(row for row in bond_price.cashflows
                  if row.payment_date <= contract.forward_maturity)
    entitled = tuple(row for row in bond_price.cashflows
                     if row.payment_date > contract.forward_maturity)
    income = _selected_curve(market, bond.income_curve_id, bond.currency)
    income_curve = _discount_curve(income, security_spread if spread_on_income_curve else 0.0)
    settlement_discount = _selected_curve(market, contract.discount_curve_id, bond.currency)
    payoff_curve = _discount_curve(settlement_discount, 0.0)
    coupon_rates = {row.payment_date: row.coupon_rate for row in entitled if row.coupon_rate is not None}
    accrued_plan = geometry.accrued_coupon_plan
    accrued = delivery_accrued_amount(
        geometry, holdings=bond.holdings,
        coupon_rate=coupon_rates[accrued_plan.coupon.payment_date] if accrued_plan else None)
    dirty_forward = fsum(row.signed_npv for row in entitled) / _df(income_curve, contract.forward_maturity)
    dirty_strike = geometry.strike_amount + (accrued if contract.price_basis == "clean" else 0.0)
    payoff_date = geometry.payoff_date
    direction = geometry.direction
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
        bond_delivery_date=geometry.delivery_date, payoff_date=payoff_date,
        effective_face_at_delivery=geometry.effective_face_at_delivery, dirty_forward_amount=dirty_forward,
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
