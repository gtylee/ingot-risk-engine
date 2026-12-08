"""Deterministic CPI and YoY inflation swap valuation on selected curves."""
from __future__ import annotations

from dataclasses import dataclass
from math import fsum, isfinite

import QuantLib as ql

from ingot.cashflows.ore_swap import DatedSwapCouponValue, evaluate_ore_swap_leg
from ingot.conventions.daycounts import day_counter
from ingot.conventions.inflation import (
    inflation_fixing_scope, inflation_index, inflation_interpolation, month_start,
)
from ingot.market.inflation import InflationSwapMarket
from ingot.market_builders.curve_nodes import DiscountCurveNodes
from ingot.products.inflation_terms import InflationSwapContract


@dataclass(frozen=True, slots=True)
class InflationSwapPrice:
    trade_id: str
    currency: str
    npv: float
    cashflows: tuple[DatedSwapCouponValue, ...]
    market: InflationSwapMarket


def _inflation_cashflows(contract: InflationSwapContract,
                         market: InflationSwapMarket) -> tuple[DatedSwapCouponValue, ...]:
    leg = contract.inflation_leg
    curve = market.inflation_curve
    sign = -1 if leg.schedule.payer else 1
    qasof = ql.Date.from_date(market.asof)
    discount_dates, discount_factors = zip(*market.discount_curve.knots)
    discount = DiscountCurveNodes(discount_dates, discount_factors).to_quantlib(
        day_counter(market.discount_curve.day_count), extrapolate=market.discount_curve.extrapolate)
    dc = day_counter(leg.schedule.coupon_day_count)
    lag = ql.Period(leg.observation_lag)
    interpolation = inflation_interpolation(leg.interpolation)
    rows = []
    with inflation_fixing_scope(curve.asof, curve.index_name, curve.history) as zero_index:
        ts = curve.to_quantlib()
        if leg.kind == "CPI":
            index = inflation_index(curve.index_name, ql.ZeroInflationTermStructureHandle(ts))
        else:
            index = ql.YoYInflationIndex(zero_index, ql.YoYInflationTermStructureHandle(ts))
            pricer = ql.BlackYoYInflationCouponPricer(
                ql.YoYOptionletVolatilitySurfaceHandle(), ql.YieldTermStructureHandle(discount))
        for item in leg.coupons:
            start, end, payment = (ql.Date.from_date(d) for d in
                                   (item.accrual_start, item.accrual_end, item.payment_date))
            if leg.kind == "CPI":
                cp = ql.CPICoupon(leg.base_cpi, payment, item.notional, start, end,
                                  index, lag, interpolation, dc, leg.fixed_rate)
                # QL-Python does not expose CPICoupon::setPricer. For an
                # uncollared coupon, ORE/QL CPICouponPricer::swapletRate
                # is exactly fixedRate * indexFixing / contractual base CPI.
                # QL still supplies the observation, seasonality, fixing and
                # accrual semantics; we do not implement the forecast model.
                fixing = float(cp.indexFixing())
                rate = leg.fixed_rate * fixing / leg.base_cpi
            else:
                cp = ql.YoYInflationCoupon(payment, item.notional, start, end,
                                           leg.fixing_days, index, lag, interpolation,
                                           dc, leg.gearing, leg.spread)
                ql.setCouponPricer(ql.Leg([cp]), pricer)
                fixing, rate = float(cp.indexFixing()), float(cp.rate())
            accrual = float(cp.accrualPeriod())
            signed_amount = sign * item.notional * rate * accrual
            settled = item.payment_date <= market.asof
            factor = None if settled else float(discount.discount(payment))
            npv = 0.0 if settled else signed_amount * factor
            # The vanilla CPI pricer's accrued calculation is the same
            # contractual rate times the QL accrued period.
            accrued = 0.0 if settled or qasof <= start else (
                sign * item.notional * rate * float(dc.yearFraction(start, min(qasof, end))))
            fixing_day = cp.fixingDate().to_date()
            month = month_start(fixing_day)
            fixing_source = "projected" if index.needsForecast(cp.fixingDate()) else "global"
            if interpolation == ql.CPI.Linear and fixing_day != month:
                next_month = ql.Date.from_date(month) + ql.Period("1M")
                if index.needsForecast(next_month):
                    fixing_source = "projected"
            if not all(isfinite(v) for v in (fixing, rate, accrual, signed_amount, accrued, npv)):
                raise ValueError("nonfinite inflation coupon valuation")
            rows.append(DatedSwapCouponValue(
                trade_id=contract.trade_id, leg_number=leg.leg_number,
                coupon_number=item.number, accrual_start=item.accrual_start,
                accrual_end=item.accrual_end, payment_date=item.payment_date,
                signed_amount=signed_amount, signed_accrued_amount=accrued,
                signed_npv=npv, settled=settled, fixing_source=fixing_source,
                discount_source_identity=market.discount_curve.resolve(market.asof).source_identity,
                forward_source_identity=curve.source_identity,
                coupon_rate=rate, accrual_fraction=accrual, notional=item.notional,
                fixing_date=fixing_day, fixing_value=fixing, discount_factor=factor,
                currency=leg.currency, flow_type="Inflation",
            ))
    return tuple(rows)


def price_inflation_swap(contract: InflationSwapContract, market: InflationSwapMarket) -> InflationSwapPrice:
    """Local-currency NPV; no implicit FX conversion or unsupported fallback."""
    if not isinstance(contract, InflationSwapContract) or not isinstance(market, InflationSwapMarket):
        raise TypeError("typed inflation swap contract and market required")
    leg = contract.inflation_leg
    if (contract.currency != market.currency or leg.index_name != market.inflation_curve.index_name
            or market.inflation_curve.kind != ("ZC" if leg.kind == "CPI" else "YY")
            or contract.floating_leg.terms.index_name != market.projection_index):
        raise ValueError("inflation swap index/currency/curve roles do not match")
    inflation = _inflation_cashflows(contract, market)
    floating = evaluate_ore_swap_leg(
        contract.floating_leg, asof=market.asof, global_fixings=market.nominal_fixings,
        discount_curve=market.discount_curve.resolve(market.asof),
        projection_curves={market.projection_index: market.projection_curve.resolve(market.asof)},
        today_fixing=("historical" if (market.projection_index, market.asof)
                      in market.nominal_fixings else "projected"),
        use_at_par_coupons_curves=market.use_at_par_coupons_curves,
        use_at_par_coupons_trades=market.use_at_par_coupons_trades,
    )
    cashflows = tuple(sorted(inflation + floating, key=lambda row: (row.leg_number, row.coupon_number)))
    return InflationSwapPrice(contract.trade_id, contract.currency,
                              fsum(row.signed_npv for row in cashflows), cashflows, market)
