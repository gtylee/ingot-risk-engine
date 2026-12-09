"""Fixed, floating and zero-coupon cash bonds with explicit market roles.

Use the existing dated coupon compiler/evaluator for fixed and floating legs.
Credit recovery follows ORE's DiscountingRiskyBondEngine: survival-weighted
cashflows, recovery of nominal at coupon interval midpoints (time-stepped
redemption-only bonds), and income-curve/survival conditional settlement value.
This is a bounded deterministic valuation, not stochastic credit dynamics.
"""
from __future__ import annotations

from collections.abc import Mapping
from datetime import date, timedelta
from math import fsum, isfinite

import QuantLib as ql

from ingot.cashflows.amounts import discounted_cashflow_value
from ingot.cashflows.schedules import _calendar, _ql_date, _pydate
from ingot.conventions.daycounts import day_counter
from ingot.domain.validation import _finite
from ingot.errors import UnsupportedAnalyticsError
from ingot.market.native_inputs import MarketInputs
from ingot.products.bond_terms import BondContract, BondCreditTerms, BondCashflowValue, BondPrice
from ingot.products.bond_cashflows import (
    compile_bond_cashflows, value_bond_coupons, accrued_bond_interest,
)


def _selected_curve(market: MarketInputs, curve_id: str, currency: str):
    matches = [curve for curve in market.curves if curve.curve_id == curve_id]
    if not matches:
        raise ValueError(f"missing bond curve {curve_id!r}")
    if matches[0].currency != currency:
        raise ValueError(f"bond curve {curve_id!r} has the wrong currency")
    return matches[0].resolve(market.asof)


def _discount_curve(source, spread: float):
    """QuantLib's dated log-linear view, with the configured continuous spread."""
    counter = day_counter(source.day_count)
    curve = ql.DiscountCurve([_ql_date(day) for day, _ in source.knots],
                             [df for _, df in source.knots], counter,
                             ql.NullCalendar(), ql.LogLinear())
    if source.extrapolation:
        curve.enableExtrapolation()
    if spread:
        spreaded = ql.ZeroSpreadedTermStructure(
            ql.YieldTermStructureHandle(curve), ql.QuoteHandle(ql.SimpleQuote(spread)))
        if source.extrapolation:
            spreaded.enableExtrapolation()
        return spreaded
    return curve


def _df(curve, day: date) -> float:
    value = float(curve.discount(_ql_date(day)))
    if not isfinite(value) or value <= 0:
        raise ValueError("bond discount factors must be positive and finite")
    return value


def _survival(credit, day: date) -> float:
    value = 1.0 if credit is None else float(credit.survival_curve.survival(day))
    if not isfinite(value) or not 0 <= value <= 1:
        raise ValueError("bond survival probability must lie between zero and one")
    return value


def _recovery_intervals(compiled, coupon_rows, asof, maturity, timestep):
    if compiled.coupons:
        for row in coupon_rows:
            coupon = row.value
            yield max(asof, coupon.accrual_start), coupon.accrual_end, coupon.notional
    else:
        # ORE's redemption-only branch uses the redemption payment as nominal
        # (equal to face on a source ZeroCouponBond, which redeems at par).
        redemption = compiled.principal.repayments[-1].cash_amount
        start = asof
        while start < maturity:
            end = min(_pydate(_ql_date(start) + timestep), maturity)
            yield start, end, redemption
            start = end


def price_bond(
    contract: BondContract,
    market: MarketInputs,
    *,
    projection_curve_id: str | None = None,
    projection_curve_ids: Mapping[str, str] | None = None,
    credit: BondCreditTerms | None = None,
    security_spread: float = 0.0,
    spread_on_income_curve: bool = True,
    recovery_timestep: str = "3M",
    today_fixing: str = "historical",
    include_reference_date_flows: bool = False,
    use_at_par_coupons_curves: bool = True,
    use_at_par_coupons_trades: bool = True,
) -> BondPrice:
    """Value a cash bond from supplied, identified curves and historical fixings.

    ``reference_curve_id`` prices the payments. The separate income curve
    compounds the settlement value, defaulting to the reference curve only
    when no income role was specified. ``security_spread`` is a continuous
    zero-rate spread, not a hazard shock. Floating coupons always require a
    separately selected projection curve, even when supplied with the same ID.
    A single index accepts ``projection_curve_id``; multiple indexes require an
    exact ``projection_curve_ids`` mapping. Explicit repayments retire face on
    their payment dates, so clean/dirty quotes use remaining rather than
    original face. Ex-coupon entitlement follows QuantLib for non-credit
    fixed and IBOR bonds, and is evaluated separately at asof and settlement.
    """
    if not isinstance(contract, BondContract) or not isinstance(market, MarketInputs):
        raise TypeError("resolved BondContract and MarketInputs are required")
    if market.index_conventions:
        raise UnsupportedAnalyticsError("bond pricing does not yet propagate configured index conventions")
    _finite(security_spread, "security_spread")
    if (today_fixing not in {"historical", "projected"} or
            any(type(flag) is not bool for flag in (spread_on_income_curve,
                include_reference_date_flows, use_at_par_coupons_curves, use_at_par_coupons_trades))):
        raise ValueError("bond fixing and settlement policies must be explicit")
    try:
        timestep = ql.Period(recovery_timestep)
        if timestep.length() <= 0:
            raise ValueError
    except (TypeError, RuntimeError, ValueError) as exc:
        raise ValueError("recovery timestep must be a positive period") from exc
    asof = market.asof
    if (contract.credit_curve_id is None) != (credit is None):
        raise ValueError("bond credit role must match its supplied market credit terms")
    if credit is not None:
        if (not isinstance(credit, BondCreditTerms) or credit.credit_curve_id != contract.credit_curve_id
                or credit.survival_curve.reference_date != asof):
            raise ValueError("bond credit role and reference date must match")
    reference = _selected_curve(market, contract.reference_curve_id, contract.currency)
    income = _selected_curve(market, contract.income_curve_id or contract.reference_curve_id,
                             contract.currency)
    floating = set(contract.floating_indices)
    if projection_curve_ids is not None and projection_curve_id is not None:
        raise ValueError("choose one projection curve input")
    if projection_curve_ids is None:
        ids = ({next(iter(floating)): projection_curve_id}
               if len(floating) == 1 and projection_curve_id is not None else {})
        if projection_curve_id is not None and len(floating) != 1:
            raise ValueError("one projection curve ID requires exactly one floating index")
    else:
        if not isinstance(projection_curve_ids, Mapping):
            raise TypeError("projection curve IDs must be an index-to-curve mapping")
        ids = dict(projection_curve_ids)
        if any(not isinstance(key, str) or not isinstance(value, str) or not value.strip()
               for key, value in ids.items()):
            raise ValueError("projection mapping requires named indexes and curve IDs")
    if ids.keys() != floating:
        raise ValueError("floating bonds require an explicit projection curve role for every index")
    projections = {index: _selected_curve(market, curve_id, contract.currency)
                   for index, curve_id in ids.items()}
    discount = _discount_curve(reference, security_spread)
    income_discount = _discount_curve(income, security_spread if spread_on_income_curve else 0.0)
    compiled = compile_bond_cashflows(contract)
    maturity = compiled.maturity
    rows = value_bond_coupons(
        contract, compiled, market, reference, projections, today_fixing,
        include_reference_date_flows, use_at_par_coupons_curves, use_at_par_coupons_trades)
    settlement = max(contract.issue_date, _pydate(_calendar(contract.settlement_calendar).advance(
        _ql_date(asof), contract.settlement_days, ql.Days)))
    holding = contract.holdings
    cashflows: list[BondCashflowValue] = []
    valuation_pvs = []
    after = []
    recovery_pvs = []

    def contractual(payment, amount, kind, coupon=None, ex_date=None):
        if payment < asof or (payment == asof and not include_reference_date_flows):
            return
        df, survival = _df(discount, payment), _survival(credit, payment)
        pv = discounted_cashflow_value(amount, df) * survival
        precedes = payment < settlement or (payment == settlement and not include_reference_date_flows)
        ex_asof = ex_date is not None and ex_date <= asof
        ex_settlement = ex_date is not None and ex_date <= settlement and not precedes
        if not ex_asof:
            valuation_pvs.append(pv)
        if not precedes and not ex_settlement:
            after.append(pv)
        cashflows.append(BondCashflowValue(
            payment, kind, holding * amount, holding * (0.0 if ex_asof else pv), df, survival, precedes,
            coupon.accrual_start if coupon else None, coupon.accrual_end if coupon else None,
            coupon.coupon_rate if coupon else None, coupon.fixing_date if coupon else None,
            coupon.fixing_value if coupon else None, coupon.fixing_source if coupon else None,
            ex_date, ex_asof, ex_settlement))

    for row in rows:
        coupon = row.value
        contractual(coupon.payment_date, coupon.signed_amount, coupon.flow_type, coupon,
                    row.plan.ex_coupon_date)
    for i, repayment in enumerate(compiled.principal.repayments):
        kind = "Redemption" if i == len(compiled.principal.repayments) - 1 else "AmortizingPayment"
        contractual(repayment.payment_date, repayment.cash_amount, kind)
    if credit is not None and credit.recovery_rate:
        for start, end, nominal in _recovery_intervals(compiled, rows, asof, maturity, timestep):
            if start >= end:
                continue
            probability = _survival(credit, start) - _survival(credit, end)
            if probability < 0:
                raise ValueError("bond recovery requires nonincreasing survival")
            if probability == 0:
                continue
            midpoint = start + timedelta(days=(end - start).days // 2)
            amount = nominal * credit.recovery_rate * probability
            df = _df(discount, midpoint)
            pv = discounted_cashflow_value(amount, df)
            recovery_pvs.append(pv)
            # Native ORE includes the recovery contribution in settlement NPV,
            # even for an interval starting before the settlement date.
            after.append(pv)
            valuation_pvs.append(pv)
            cashflows.append(BondCashflowValue(midpoint, "ExpectedRecovery", holding * amount,
                holding * pv, df, None, False, start, end))
    npv = fsum(valuation_pvs)
    if not after:
        settlement_value = 0.0
    else:
        survival_at_settlement = _survival(credit, settlement)
        if survival_at_settlement <= 0:
            raise ValueError("conditional bond settlement requires positive survival")
        settlement_value = fsum(after) / (_df(income_discount, settlement) * survival_at_settlement)
    accrued = accrued_bond_interest(rows, settlement)
    # Price quotes are per 100 of outstanding face, independent of holdings.
    # QuantLib regards principal as retired on the redemption date itself.
    # Even an explicitly included same-day payment stays a monetary value,
    # not a price quotation on a now-retired face amount.
    outstanding = compiled.principal.outstanding_balance(settlement)
    dirty = 100.0 * settlement_value / outstanding if outstanding else 0.0
    accrued_per100 = 100.0 * accrued / outstanding if outstanding else 0.0
    if not all(isfinite(value) for value in (holding * npv, holding * settlement_value,
            holding * accrued, dirty, accrued_per100, holding * fsum(recovery_pvs))):
        raise ValueError("bond valuation and holdings must produce finite monetary values")
    if any(not isfinite(flow.signed_amount) or not isfinite(flow.signed_npv) for flow in cashflows):
        raise ValueError("bond cashflow and holdings must produce finite monetary values")
    cashflows.sort(key=lambda row: row.payment_date)
    return BondPrice(contract.trade_id, contract.security_id, contract.currency, asof,
        settlement, maturity, holding * npv, holding * settlement_value, holding * accrued,
        dirty, dirty - accrued_per100, accrued_per100, holding * fsum(recovery_pvs), tuple(cashflows),
        reference.source_identity, income.source_identity,
        next(iter(projections.values())).source_identity if len(projections) == 1 else None,
        contract.credit_curve_id, credit.survival_curve.provenance if credit else None, security_spread,
        outstanding, tuple(sorted((index, curve.source_identity) for index, curve in projections.items())))


__all__ = ["BondContract", "BondCreditTerms", "BondCashflowValue", "BondPrice", "price_bond"]
