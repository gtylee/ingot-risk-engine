"""Pure signed-cashflow valuation for the first INGOT acceptance slice."""

from __future__ import annotations

from math import isfinite

from ingot.domain import CompiledCashflow, PricedCashflow, PricingResult, RunRequest


class UnsupportedConfiguration(ValueError):
    """Raised when a request is outside the explicitly supported MVP."""


def price(request: RunRequest, flows: tuple[CompiledCashflow, ...]) -> PricingResult:
    """Discount already-compiled fixed/float cashflows without external I/O.

    ``coupon`` is the period rate (fixed rate or already-resolved floating rate
    including spread); ``accrual`` is the year fraction. Payer flows are
    negative from the trade's perspective and receiver flows are positive.
    This first slice has no FX conversion: all priced cashflows must be in the
    valuation base currency.
    """
    if not isinstance(request, RunRequest):
        raise TypeError("request must be a RunRequest")
    flows = tuple(flows)
    if any(not isinstance(flow, CompiledCashflow) for flow in flows):
        raise TypeError("flows must contain CompiledCashflow values")

    trades_by_id = {trade.trade_id: trade for trade in request.portfolio}
    npvs = {trade_id: 0.0 for trade_id in trades_by_id}
    seen: set[tuple[str, int, int]] = set()
    priced: list[PricedCashflow] = []

    for flow in flows:
        if flow.trade_id not in trades_by_id:
            raise ValueError(f"cashflow refers to unknown trade {flow.trade_id!r}")
        key = (flow.trade_id, flow.leg_no, flow.cashflow_no)
        if key in seen:
            raise ValueError(f"duplicate cashflow key: {key!r}")
        seen.add(key)
        trade = trades_by_id[flow.trade_id]
        if flow.leg_no >= len(trade.legs):
            raise ValueError(f"cashflow refers to missing leg {flow.leg_no} on {flow.trade_id!r}")
        leg = trade.legs[flow.leg_no]
        if flow.payer != leg.payer or flow.currency != leg.currency:
            raise ValueError(f"cashflow payer/currency does not match leg {flow.leg_no} on {flow.trade_id!r}")
        if flow.currency != request.context.base_currency:
            raise UnsupportedConfiguration(
                f"FX conversion for {flow.currency} cashflows into {request.context.base_currency} is not implemented"
            )
        if flow.pay_date <= request.context.asof:
            raise UnsupportedConfiguration(
                f"cashflow {key!r} is due on or before valuation date; settled/accrued cashflow treatment is not implemented"
            )

        unsigned = flow.notional * flow.coupon * flow.accrual
        amount = -unsigned if flow.payer else unsigned
        present_value = amount * flow.discount_factor
        if not isfinite(amount) or not isfinite(present_value):
            raise ValueError(f"non-finite amount or PV for cashflow {key!r}")
        priced_flow = PricedCashflow(flow=flow, amount=amount, present_value=present_value)
        priced.append(priced_flow)
        npvs[flow.trade_id] += present_value

    return PricingResult(
        context=request.context,
        trades=request.portfolio,
        cashflows=tuple(priced),
        npvs=npvs,
    )
