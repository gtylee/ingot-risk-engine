"""Deterministic CPI bond cashflows using QuantLib's scoped monthly observations.

ORE QuantExt CPILeg separates principal observation from the final payment lag;
CPICouponPricer accrues with the settlement-date CPI ratio, not the coupon's
future maturity index ratio. No credit model, forecast flooring, or real quote
conversion is inferred from the bond's currency or index.
"""
from __future__ import annotations

from datetime import date
from math import fsum, isfinite

import QuantLib as ql

from ingot.cashflows.amounts import discounted_cashflow_value
from ingot.cashflows.schedules import _calendar, _convention, _ql_date, _pydate
from ingot.conventions.daycounts import day_counter
from ingot.conventions.inflation import inflation_fixing_scope, inflation_index, inflation_interpolation
from ingot.domain.validation import _finite
from ingot.errors import UnsupportedInputError
from ingot.market.inflation import InflationCurve
from ingot.market.native_inputs import MarketInputs
from ingot.products.bond import _selected_curve, _discount_curve, _df
from ingot.products.bond_terms import BondCashflowValue
from ingot.products.inflation_bond_terms import InflationBondContract, InflationBondPrice


def _observation(index, day: ql.Date, lag: ql.Period, interpolation: int):
    """Use QL CPI interpolation, reporting only the periods it actually needs."""
    fixing_day = day - lag
    start, end = ql.inflationPeriod(fixing_day, index.frequency())
    forecast = index.needsForecast(start)
    if interpolation == ql.CPI.Linear and day != ql.inflationPeriod(day, index.frequency())[0]:
        forecast = forecast or index.needsForecast(end + 1)
    fixing = float(ql.CPI.laggedFixing(index, day, lag, interpolation))
    if not isfinite(fixing) or fixing <= 0:
        raise ValueError("positive finite CPI observation required")
    return _pydate(fixing_day), fixing, "projected" if forecast else "global"


def _redemption_dates(contract: InflationBondContract) -> tuple[date, date]:
    bond = contract.bond
    if contract.coupons:
        # QuantExt CPILeg: observation = adjusted accrual end; payment =
        # business-day advancement by the configured payment lag.
        final = contract.coupons[-1]
        terms = bond.coupon_terms
        observation = _calendar(terms.payment_calendar).adjust(
            _ql_date(final.accrual_end), _convention(terms.payment_convention))
        return _pydate(observation), final.payment_date
    observation = _calendar(bond.settlement_calendar).adjust(
        _ql_date(bond.maturity_date), _convention(bond.redemption_convention))
    return _pydate(observation), _pydate(observation)


def price_inflation_bond(
    contract: InflationBondContract,
    market: MarketInputs,
    inflation_curve: InflationCurve,
    *,
    security_spread: float = 0,
    spread_on_income_curve: bool = True,
    include_reference_date_flows: bool = False,
) -> InflationBondPrice:
    """Return local-currency NPV, settlement value and nominal clean/dirty prices.

    Reuses the plain bond's explicitly selected reference and income curves.
    QuantLib scope installs only supplied CPI observations and restores process
    state. An uncertain principal deflation floor needs a CPI option model and
    fails closed rather than applying a max to an expectation.
    """
    if (not isinstance(contract, InflationBondContract) or not isinstance(market, MarketInputs)
            or not isinstance(inflation_curve, InflationCurve)):
        raise TypeError("typed CPI bond, nominal market and inflation curve required")
    bond = contract.bond
    if (inflation_curve.kind != "ZC" or inflation_curve.index_name != contract.index_name
            or inflation_curve.currency != bond.currency or inflation_curve.asof != market.asof
            or inflation_curve.curve_id != contract.inflation_curve_id):
        raise ValueError("CPI bond inflation curve identity, index, currency and asof must match")
    _finite(security_spread, "security_spread")
    if any(type(v) is not bool for v in (spread_on_income_curve, include_reference_date_flows)):
        raise ValueError("explicit boolean bond settlement policies required")
    asof = market.asof
    reference = _selected_curve(market, bond.reference_curve_id, bond.currency)
    income = _selected_curve(market, bond.income_curve_id or bond.reference_curve_id, bond.currency)
    discount = _discount_curve(reference, security_spread)
    income_discount = _discount_curve(income, security_spread if spread_on_income_curve else 0)
    settlement = max(bond.issue_date, _pydate(_calendar(bond.settlement_calendar).advance(
        _ql_date(asof), bond.settlement_days, ql.Days)))
    qsettle = _ql_date(settlement)
    redemption_observation, maturity = _redemption_dates(contract)
    lag = ql.Period(contract.observation_lag)
    interpolation = inflation_interpolation(contract.interpolation)
    holding = bond.holdings
    before, after, cashflows = [], [], []
    accrued = 0.0

    def eligible(day):
        return day > asof or (day == asof and include_reference_date_flows)

    def record(day, kind, amount, *, item=None, rate=None, fixing=None):
        factor = _df(discount, day)
        pv = discounted_cashflow_value(amount, factor)
        pre = day < settlement or (day == settlement and not include_reference_date_flows)
        (before if pre else after).append(pv)
        fixing_date, fixing_value, fixing_source = fixing if fixing is not None else (None,) * 3
        cashflows.append(BondCashflowValue(
            day, kind, holding * amount, holding * pv, factor, None, pre,
            item.accrual_start if item else None, item.accrual_end if item else None,
            rate, fixing_date, fixing_value, fixing_source,
        ))

    with inflation_fixing_scope(asof, inflation_curve.index_name, inflation_curve.history):
        zero_curve = inflation_curve.to_quantlib()
        index = inflation_index(contract.index_name, ql.ZeroInflationTermStructureHandle(zero_curve))
        terms = bond.coupon_terms
        dc = day_counter(terms.coupon_day_count) if terms else None
        active = [item for item in contract.coupons if eligible(item.payment_date)]
        next_payment = min((item.payment_date for item in active if item.payment_date > settlement), default=None)
        for item in active:
            start, end, payment = map(_ql_date, (item.accrual_start, item.accrual_end, item.payment_date))
            fixing = None
            if contract.coupon_indexed:
                coupon = ql.CPICoupon(contract.base_cpi, payment, item.notional, start, end,
                                      index, lag, interpolation, dc, terms.fixed_rate)
                coupon.setPricer(ql.CPICouponPricer())
                fixing = _observation(index, end, lag, interpolation)
            else:
                coupon = ql.FixedRateCoupon(payment, item.notional, terms.fixed_rate, dc, start, end)
            record(item.payment_date, "InflationCoupon" if contract.coupon_indexed else "Fixed",
                   float(coupon.amount()), item=item, rate=float(coupon.rate()), fixing=fixing)
            # QL's CPICouponPricer::accruedRate(d) uses d's lagged index,
            # even when the end-of-coupon observation is still forecast.
            if item.payment_date == next_payment:
                accrued += float(coupon.accruedAmount(qsettle))

        if eligible(maturity):
            principal = bond.face_amount * bond.redemption_per100 / 100.0
            fixing = None
            if contract.redemption_indexed:
                qobservation = _ql_date(redemption_observation)
                fixing = _observation(index, qobservation, lag, interpolation)
                principal_flow = ql.CPICashFlow(
                    principal, index, _ql_date(bond.issue_date) - lag, contract.base_cpi,
                    qobservation, lag, interpolation, _ql_date(maturity), False)
                amount = float(principal_flow.amount())
                if contract.deflation_floor:
                    if fixing[2] != "global":
                        raise UnsupportedInputError("unfixed CPI deflation floor requires a CPI option model")
                    amount = max(principal, amount)
            else:
                amount = principal
            record(maturity, "InflationRedemption" if contract.redemption_indexed else "Redemption",
                   amount, fixing=fixing)

    npv = fsum((*before, *after))
    settlement_value = fsum(after) / _df(income_discount, settlement) if after else 0.0
    dirty = 100 * settlement_value / bond.face_amount if settlement < maturity else 0.0
    accrued_per100 = 100 * accrued / bond.face_amount if settlement < maturity else 0.0
    values = (holding * npv, holding * settlement_value, holding * accrued, dirty, accrued_per100)
    if not all(isfinite(v) for v in values) or any(not isfinite(row.signed_amount)
                                                  or not isfinite(row.signed_npv) for row in cashflows):
        raise ValueError("CPI bond values must be finite")
    cashflows.sort(key=lambda row: row.payment_date)
    return InflationBondPrice(
        trade_id=bond.trade_id, security_id=bond.security_id, currency=bond.currency,
        asof=asof, settlement_date=settlement, maturity_date=maturity,
        signed_npv=values[0], signed_settlement_value=values[1], signed_accrued_amount=values[2],
        dirty_price_per100=dirty, clean_price_per100=dirty-accrued_per100,
        accrued_per100=accrued_per100, signed_recovery_npv=0.0, cashflows=tuple(cashflows),
        reference_curve_identity=reference.source_identity, income_curve_identity=income.source_identity,
        projection_curve_identity=None, credit_curve_id=None, credit_curve_provenance=None,
        security_spread=security_spread, outstanding_face_at_settlement=bond.face_amount if settlement < maturity else 0.0,
        projection_curve_identities=(), inflation_curve_identity=inflation_curve.source_identity,
        contractual_base_cpi=contract.base_cpi,
    )


__all__ = ["InflationBondContract", "InflationBondPrice", "price_inflation_bond"]
