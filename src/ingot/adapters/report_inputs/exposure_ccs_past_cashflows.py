"""Bounded report-only CCS cashflows on the valuation date."""
from __future__ import annotations

from ingot.errors import UnsupportedCcsPaymentControlError
from ingot.reports.ore_cashflow import OreCashflowReportRow


def _fixed_asof_principal_events(assembly, book):
    """Yield only the principal events that are safe to include on as-of."""
    asof = assembly.asof
    reason = "CCS payment controls support fixed as-of principal only"
    if book.ordinary and any(flow.pay_date <= asof for flow in book.ordinary.cashflows):
        raise UnsupportedCcsPaymentControlError(reason)
    for contract in book.cross_currency.contracts:
        if any(coupon.payment_date <= asof for coupon in contract.coupons):
            raise UnsupportedCcsPaymentControlError(reason)
        counts: dict[int, int] = {}
        for event in contract.principal_events:
            counts[event.leg_no] = counts.get(event.leg_no, 0) + 1
            if event.payment_date > asof:
                continue
            if event.payment_date < asof or event.fixed_notional is None or event.reset_notional is not None:
                raise UnsupportedCcsPaymentControlError(reason)
            yield contract, event, counts[event.leg_no]


def require_fixed_asof_principal_scope(assembly, book) -> None:
    """Check every settled/date-zero flow before enabling ordinary inclusion."""
    for _ in _fixed_asof_principal_events(assembly, book):
        pass


def asof_principal_report_rows(assembly, book) -> tuple[OreCashflowReportRow, ...]:
    """Admit fixed as-of principal only; never feed these rows into pricing."""
    base = assembly.report_request.base_currency
    pricing = assembly.roles["pricing"]
    rows = []
    for contract, event, number in _fixed_asof_principal_events(assembly, book):
        amount = event.signed_amount()
        fx = pricing.local_to(event.currency, base)
        rows.append(OreCashflowReportRow(
            trade_id=contract.trade_id, trade_type="Swap",
            cashflow_no=number, leg_no=event.leg_no + 2,
            payment_date=event.payment_date, flow_type="Notional",
            amount=amount, currency=event.currency, coupon=None,
            accrual=None, accrual_start=None, accrual_end=None,
            accrued_amount=None, fixing_date=None, fixing_value=None,
            notional=None, discount_factor=1.0, present_value=amount,
            fx_rate_local_to_base=fx, present_value_base=amount * fx,
            base_currency=base,
        ))
    return tuple(rows)
