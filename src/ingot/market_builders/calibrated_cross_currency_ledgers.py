"""Helper cashflows from already resolved source FX-forward and basis legs."""
from __future__ import annotations

from datetime import date
from typing import Mapping

import QuantLib as ql

from ingot.market_builders.rate_helper_cashflows import (
    RateHelperCashflow, RateHelperCashflowGroup,
)


def basis_legs_cashflows(
    curve_id: str, quote_key: str, pillar: date, *, asof: ql.Date,
    source_currency: str, target_currency: str, spot: float,
    settlement: ql.Date, curves: Mapping[str, ql.YieldTermStructure],
    legs: Mapping[str, tuple[ql.CashFlow, ...]],
) -> RateHelperCashflowGroup:
    """Render native source-receive/target-pay already valued actual-notional legs.

    The selected basis bootstrap supplies its own exact coupon conventions,
    notional, spread, principal and final discount curves. No cashflow terms
    are re-inferred by the reporting kernel.
    """
    if set(legs) != {source_currency, target_currency} or set(curves) != set(legs):
        raise ValueError("cross-currency ledger has mismatched currencies")
    fx = (spot * curves[target_currency].discount(settlement)
          / curves[source_currency].discount(settlement))
    result = []
    for leg_no, currency in enumerate((source_currency, target_currency)):
        sign = 1.0 if leg_no == 0 else -1.0
        curve = curves[currency]
        for cashflow_no, flow in enumerate(legs[currency], 1):
            pay = flow.date()
            df = float(curve.discount(pay))
            coupon = ql.as_coupon(flow)
            if coupon is None:
                result.append(RateHelperCashflow(leg_no, cashflow_no, pay.to_date(),
                    currency, sign * float(flow.amount()) * 1e6, df, "Notional"))
                continue
            floating = ql.as_floating_rate_coupon(flow)
            if floating is None or floating.gearing() == 0:
                raise ValueError("configured cross-currency helper is not a floating coupon")
            fixing = floating.fixingDate()
            rate = float(coupon.rate())
            fixing_value = (rate - float(floating.spread())) / float(floating.gearing())
            result.append(RateHelperCashflow(
                leg_no, cashflow_no, pay.to_date(), currency,
                sign * float(coupon.amount()) * 1e6, df,
                "InterestProjected" if fixing > asof else "Interest",
                rate, float(coupon.accrualPeriod()), coupon.accrualStartDate().to_date(),
                coupon.accrualEndDate().to_date(), sign * float(coupon.accruedAmount(asof)) * 1e6,
                fixing.to_date(), fixing_value, float(coupon.nominal()) * 1e6))
    return RateHelperCashflowGroup(curve_id, "XCCY Swap", target_currency,
        ((source_currency, float(fx)), (target_currency, 1.)), quote_key, pillar, tuple(result))
