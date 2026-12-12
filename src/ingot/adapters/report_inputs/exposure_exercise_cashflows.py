"""Native deterministic coupon and premium report rows for source exercise trades."""
from __future__ import annotations

from datetime import date

import QuantLib as ql

from ingot.reports.ore_cashflow import OreCashflowReportRow


def exercise_coupon_rows(*, trade_id: str, trade_type: str, leg_order: tuple[str, ...],
                         swap, payer: bool, position: float, asof: date,
                         currency: str, base_currency: str,
                         discount: ql.YieldTermStructure, first_notice: date | None = None):
    """Report latent swaption or live swap legs in original source order."""
    if set(leg_order) != {"Fixed", "Floating"} or len(leg_order) != 2:
        raise ValueError("exercise cashflow report requires original fixed/Ibor leg order")
    if currency != base_currency:
        raise ValueError("exercise cashflow report requires same valuation and base currency")
    qasof = ql.Date.from_date(asof)
    qnotice = ql.Date.from_date(first_notice) if first_notice is not None else None
    legs = {"Fixed": (swap.fixedLeg(), payer), "Floating": (swap.floatingLeg(), not payer)}
    rows = []
    for leg_no, kind in enumerate(leg_order):
        leg, pay = legs[kind]
        if qnotice is not None:
            leg = tuple(flow for flow in leg
                        if ql.as_coupon(flow).accrualStartDate() >= qnotice)
        sign = (-1. if pay else 1.) * position
        for number, flow in enumerate(leg, 1):
            if flow.date() <= qasof:
                continue
            coupon = ql.as_coupon(flow)
            if coupon is None:
                raise ValueError("exercise report only supports coupon swaps")
            fixing, fixing_value = None, None
            flow_type = "Interest"
            if kind == "Floating":
                floating = ql.as_floating_rate_coupon(flow)
                fixing = floating.fixingDate()
                fixing_value = float(floating.indexFixing())
                if fixing > qasof:
                    flow_type = "InterestProjected"
            amount = sign * float(coupon.amount())
            df = float(discount.discount(coupon.date()))
            rows.append(OreCashflowReportRow(
                trade_id, trade_type, number, leg_no, coupon.date().to_date(), flow_type,
                amount, currency, float(coupon.rate()), float(coupon.accrualPeriod()),
                coupon.accrualStartDate().to_date(), coupon.accrualEndDate().to_date(),
                sign * float(coupon.accruedAmount(qasof)) or 0.,
                fixing.to_date() if fixing is not None else None, fixing_value,
                float(coupon.nominal()) * position, df, amount*df, 1., amount*df, base_currency,
            ))
    return tuple(rows)


def exercise_premium_row(*, trade_id, trade_type, pay_date, signed_amount,
                         currency, base_currency, discount, asof):
    if pay_date is None or signed_amount == 0. or pay_date <= asof:
        return ()
    if currency != base_currency:
        raise ValueError("exercise premium requires selected base-currency conversion")
    df = float(discount.discount(ql.Date.from_date(pay_date)))
    # Native Swaption::build passes the enum constant Position::Long to
    # the tradeMultiplier ternary in addPremiums. In this pinned ORE
    # report (not pricing) that denominator is -1. The economic premium
    # remains signed independently in the NPV and exercise ledger.
    report_amount = -signed_amount
    pv = report_amount * df
    return (OreCashflowReportRow(trade_id, trade_type, 1, 2, pay_date, "Premium",
        report_amount, currency, None, None, None, None, None, None, None, None,
        df, pv, 1., pv, base_currency),)

def historical_payment_row(*, trade_id, trade_type, kind, leg_no, pay_date,
                           signed_amount, currency, asof, discount, position):
    """Return the native simple cashflow row for a historical exercise payment."""
    if pay_date <= asof or (kind == "premium" and signed_amount == 0.):
        return ()
    df = float(discount.discount(ql.Date.from_date(pay_date)))
    # Pinned Swaption builds the premium with a constant -1 trade divisor
    # for reporting. It does not change the economic sign in the NPV.
    amount = -position * signed_amount if kind == "premium" else signed_amount
    pv = amount * df
    return (OreCashflowReportRow(
        trade_id, trade_type, 1, leg_no, pay_date,
        "Premium" if kind == "premium" else "Notional", amount, currency,
        None, None, None, None, None, None, None, None, df, pv, 1., pv, currency,
    ),)
