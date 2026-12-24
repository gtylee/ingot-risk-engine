"""Report-only rows for source-present ordinary swap cashflow history."""
from __future__ import annotations

from ingot.domain import CashflowSpec, RunRequest, Swap
from ingot.market_types import BuiltMarket
from ingot.reports.ore_cashflow import OreCashflowReportRow


def build_paid_swap_cashflow_report_rows(
    request: RunRequest, specs: tuple[CashflowSpec, ...], market: BuiltMarket,
) -> tuple[OreCashflowReportRow, ...]:
    """Build past and unpriced as-of coupon rows outside the priced ledger.

    Historical floating coupons are emitted only when their exact observed
    fixing exists in the selected market. A missing fixing is not projected
    or inferred; native ORE omits that paid row. This first slice is confined
    to swaps whose leg currency is the report base currency.
    """
    if not isinstance(request, RunRequest) or not isinstance(market, BuiltMarket):
        raise TypeError("typed ordinary request and built market are required")
    if not request.include_past_cashflows:
        return ()
    if ("cashflow" not in request.reports
            or any(not isinstance(trade, Swap) for trade in request.portfolio)
            or any(leg.currency != request.context.base_currency
                   for trade in request.portfolio for leg in trade.legs)):
        raise ValueError("paid cashflow report rows require base-currency ordinary swaps")
    if market.asof != request.context.asof:
        raise ValueError("paid cashflow report market date differs from the request")
    trades = {trade.trade_id: trade for trade in request.portfolio}
    rows: list[OreCashflowReportRow] = []
    for spec in specs:
        if spec.trade_id not in trades:
            raise ValueError("paid cashflow schedule contains an unselected trade")
        # ORE's includePastCashflows report view includes the as-of payment
        # even when includeTodaysCashFlows excludes that payment from NPV.
        # When the live pricing ledger already contains it, do not append a
        # second report-only row.
        asof_payment = spec.pay_date == request.context.asof
        if spec.pay_date > request.context.asof or (
                asof_payment and request.context.include_asof_swap_payments):
            continue
        fixing_date = None
        fixing_value = None
        if spec.fixed_rate is not None:
            coupon = spec.fixed_rate
        else:
            fixing_date = spec.fixing_date
            if fixing_date is None or fixing_date > request.context.asof:
                continue
            fixing_value = market.fixings.get((spec.index, fixing_date))
            if fixing_value is None:
                continue
            coupon = fixing_value + spec.spread
        sign = -1.0 if spec.payer else 1.0
        amount = sign * spec.notional * spec.accrual * coupon
        rows.append(OreCashflowReportRow(
            trade_id=spec.trade_id, trade_type="Swap", cashflow_no=spec.cashflow_no,
            leg_no=spec.leg_no, payment_date=spec.pay_date, flow_type="Interest",
            amount=amount, currency=spec.currency, coupon=coupon, accrual=spec.accrual,
            accrual_start=spec.accrual_start, accrual_end=spec.accrual_end,
            accrued_amount=amount if asof_payment else 0.0,
            fixing_date=fixing_date, fixing_value=fixing_value,
            notional=spec.notional, discount_factor=1.0 if asof_payment else 0.0,
            present_value=amount if asof_payment else 0.0,
            fx_rate_local_to_base=1.0,
            present_value_base=amount if asof_payment else 0.0,
            base_currency=request.context.base_currency,
        ))
    return tuple(rows)
