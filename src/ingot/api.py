"""Native Python entrypoint for typed, in-memory portfolio analytics."""
from __future__ import annotations

from math import isfinite

from ingot.cashflows.ore_swap import SwapLegInput, evaluate_ore_swap_leg
from ingot.cashflows.schedules import ScheduleTerms
from ingot.domain.analytics import (
    AnalyticsRequest, AnalyticsResult, MarketResult, NativeCashflowValuation,
    NativePricingResult, NativeTradeValuation,
)
from ingot.domain.trades import Swap
from ingot.errors import UnsupportedAnalyticsError


def _schedule(leg) -> ScheduleTerms:
    return ScheduleTerms(
        start=leg.start, end=leg.end, tenor=leg.tenor, calendar=leg.calendar,
        convention=leg.convention, term_convention=leg.term_convention,
        rule=leg.schedule_rule, end_of_month=leg.end_of_month,
        payment_lag=leg.payment_lag, payment_calendar=leg.payment_calendar,
        payment_convention=leg.payment_convention or leg.convention,
        coupon_day_count=leg.day_count, notional=leg.notional, payer=leg.payer,
        fixed_rate=leg.fixed_rate if leg.leg_type == "fixed" else None,
        index_name=leg.index if leg.leg_type == "float" else None,
        spread=leg.spread,
        fixing_days=leg.fixing_days if leg.fixing_days_explicit else None,
        first_date=leg.first_date, next_to_last_date=leg.next_to_last_date,
    )


def _market_result(request: AnalyticsRequest, curves) -> MarketResult:
    identities = tuple(sorted(
        (curve_id, curve.source_identity) for curve_id, curve in curves.items()
    ))
    return MarketResult(request.market_configuration.configuration_id,
                        identities,
                        tuple(sorted(request.market_configuration.discount_curves.items())),
                        tuple(sorted(request.market_configuration.projection_curves.items())),
                        request.market.provenance)


def run(request: AnalyticsRequest) -> AnalyticsResult:
    """Price fixed, named term-IBOR and overnight legs from typed Python inputs.

    Scenario analytics are explicit request options and fail closed until their
    shared orchestration contracts are integrated.
    """
    if not isinstance(request, AnalyticsRequest):
        raise TypeError("run requires an AnalyticsRequest")
    if request.analytics.advanced:
        raise UnsupportedAnalyticsError(
            "native analytics not yet available: " + ", ".join(request.analytics.advanced))
    unsupported = tuple(trade.trade_id for trade in request.portfolio.trades
                        if not isinstance(trade, Swap))
    if unsupported:
        raise UnsupportedAnalyticsError(
            "native deterministic pricing currently supports swaps only: "
            + ", ".join(unsupported))

    curves = {curve.curve_id: curve.resolve(request.context.asof)
              for curve in request.market.curves}
    market_result = _market_result(request, curves)
    if not request.analytics.pricing:
        return AnalyticsResult(None, market_result)
    fixing_history = {
        key: value for key, value in request.market.fixings.items()
        if request.settings.today_fixing == "historical" or key[1] < request.context.asof
    }
    cashflows: list[NativeCashflowValuation] = []
    trade_results: list[NativeTradeValuation] = []
    for trade in request.portfolio.trades:
        trade_rows = []
        for leg_no, leg in enumerate(trade.legs):
            try:
                discount_id = request.market_configuration.discount_curves[leg.currency]
                discount = curves[discount_id]
                projections = {}
                if leg.leg_type == "float":
                    index = (leg.index or "").upper()
                    projection_id = request.market_configuration.projection_curves[index]
                    projections[index] = curves[projection_id]
            except KeyError as exc:
                raise ValueError(f"missing explicit market binding for swap leg: {exc.args[0]}") from exc
            typed_leg = SwapLegInput(trade.trade_id, leg_no + 1, leg.currency, _schedule(leg))
            values = evaluate_ore_swap_leg(
                typed_leg, asof=request.context.asof,
                global_fixings=fixing_history, discount_curve=discount,
                projection_curves=projections,
                today_fixing=request.settings.today_fixing,
                include_settled_payment=request.settings.include_settlement_date_flows,
                use_at_par_coupons_curves=request.settings.use_at_par_coupons_curves,
                use_at_par_coupons_trades=request.settings.use_at_par_coupons_trades,
            )
            for value in values:
                row = NativeCashflowValuation(
                    value.trade_id, value.leg_number, value.coupon_number,
                    value.accrual_start, value.accrual_end, value.payment_date,
                    value.signed_amount, value.signed_accrued_amount, value.signed_npv,
                    value.coupon_rate, value.accrual_fraction, value.currency,
                    value.fixing_date, value.fixing_value, value.fixing_source,
                    value.settled, value.flow_type, value.discount_source_identity,
                    value.forward_source_identity,
                )
                trade_rows.append(row)
                if request.analytics.cashflows:
                    cashflows.append(row)
        npv = sum(row.signed_npv for row in trade_rows)
        if not isfinite(npv):
            raise ValueError(f"non-finite portfolio valuation for {trade.trade_id!r}")
        trade_results.append(NativeTradeValuation(
            trade.trade_id, request.context.base_currency, npv))
    return AnalyticsResult(
        NativePricingResult(request.context, tuple(trade_results), tuple(cashflows)),
        market_result,
    )


__all__ = ["run"]
