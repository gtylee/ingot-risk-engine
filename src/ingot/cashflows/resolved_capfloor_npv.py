"""Serial native cap/floor schedule and coupon geometry for deterministic AAD."""
from dataclasses import replace

import QuantLib as ql

from ingot.cashflows.ibor import ql_ibor_coupon_projection_period
from ingot.cashflows.resolved_curve_selection import prepare_physical_curves
from ingot.conventions.indices import make_index, resolve_index
from ingot.conventions.daycounts import year_fraction
from ingot.domain.context import ValuationContext
from ingot.domain.trades import CapFloorTrade
from ingot.domain.valuation_ir import CurveBinding
from ingot.errors import UnsupportedAnalyticsError
from ingot.market.contracts import compile_capfloor_contracts
from ingot.market.native_inputs import MarketConfiguration, MarketInputs
from ingot.market.optionlet_vol_quote import FlatOptionletVolQuote
from ingot.numerical.resolved_capfloor import ResolvedCapFloorNpv, ResolvedOptionlet


def prepare_capfloor_npv(trade: CapFloorTrade, context: ValuationContext,
                        market: MarketInputs, configuration: MarketConfiguration,
                        *, quote: FlatOptionletVolQuote, at_par: bool) -> ResolvedCapFloorNpv:
    """One term-index cap/floor with a flat explicit optionlet vol (not stripped)."""
    if (not isinstance(trade, CapFloorTrade) or not isinstance(context, ValuationContext)
            or not isinstance(market, MarketInputs) or not isinstance(configuration, MarketConfiguration)
            or not isinstance(quote, FlatOptionletVolQuote) or type(at_par) is not bool):
        raise TypeError("typed cap/floor, dated market, flat vol and explicit coupon mode required")
    if market.index_conventions:
        raise UnsupportedAnalyticsError("cap/floor AAD does not yet propagate configured index conventions")
    convention = resolve_index(trade.index, tenor=trade.index_period)
    if convention.overnight or trade.currency != context.base_currency:
        raise UnsupportedAnalyticsError("cap/floor AAD supports term-index trade-currency NPV only")
    if quote.index != convention.name or quote.asof != context.asof:
        raise ValueError("flat optionlet vol must bind the exact named index and market asof")
    # Canonicalize family-plus-tenor input through the existing index registry.
    trade = replace(trade, index=convention.name)
    contract, = compile_capfloor_contracts(context, (trade,))
    bindings = (
        CurveBinding(trade.currency, "discount", configuration.discount_curves[trade.currency]),
        CurveBinding(trade.currency, "projection", configuration.projection_curves[trade.index], trade.index),
    )
    selection, geometry, times, rates = prepare_physical_curves(
        context, market, configuration.configuration_id, bindings,
        extra_definitions=(quote.definition,))
    discount, forward = (geometry[b.curve_id] for b in bindings)
    index = make_index(trade.index)
    rows = []
    for n, row in enumerate(contract.optionlets, start=1):
        if row.pay_date <= context.asof:
            continue
        common = (n, row.pay_date, row.coupon_start, row.coupon_end, row.fixing_date,
                  float(row.coupon_accrual), discount.point(row.pay_date))
        if row.fixing_date <= context.asof:
            try:
                fixing = market.fixings[(trade.index, row.fixing_date)]
            except KeyError as exc:
                raise ValueError(f"missing supplied historical fixing {trade.index} {row.fixing_date}") from exc
            rows.append(ResolvedOptionlet(*common, observed_fixing=fixing))
        else:
            start, end, accrual = ql_ibor_coupon_projection_period(
                index, ql.Date.from_date(row.fixing_date), ql.Date.from_date(row.coupon_end),
                fixing_days=contract.fixing_days, at_par=at_par)
            start, end = start.to_date(), end.to_date()
            expiry = quote.time(row.fixing_date)
            if expiry != year_fraction(quote.day_count, context.asof, row.fixing_date):
                raise ValueError("volatility clock differs from QuantLib convention")
            rows.append(ResolvedOptionlet(*common, forward_start=forward.point(start),
                        forward_end=forward.point(end), index_value_date=start, index_maturity_date=end,
                        index_accrual=accrual, expiry_time=expiry))
    if not rows:
        raise UnsupportedAnalyticsError("cap/floor requires live payable optionlets")
    return ResolvedCapFloorNpv(selection, trade, quote, at_par, times, rates,
                               tuple(geometry.values()), tuple(rows))
