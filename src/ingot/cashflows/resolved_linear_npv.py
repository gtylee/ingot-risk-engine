"""Serial source/QuantLib convention resolution for deterministic FRA and FX."""
from datetime import date

import QuantLib as ql

from ingot.cashflows.resolved_curve_selection import prepare_physical_curves
from ingot.conventions.indices import make_index, resolve_index
from ingot.domain.context import ValuationContext
from ingot.domain.fra import AdvanceFraContract
from ingot.domain.trades import FXForward
from ingot.domain.valuation_ir import CurveBinding
from ingot.errors import UnsupportedAnalyticsError
from ingot.market.fx_spot import FxSpotQuote
from ingot.market.native_inputs import MarketConfiguration, MarketInputs
from ingot.numerical.resolved_fra import ResolvedFraNpv
from ingot.numerical.resolved_fx_forward import ResolvedFxForwardNpv


def _qdate(day):
    return ql.Date(day.day, day.month, day.year)


def _pydate(day):
    return date(day.year(), day.month(), day.dayOfMonth())


def prepare_fra_npv(contract: AdvanceFraContract, context: ValuationContext,
                    market: MarketInputs, configuration: MarketConfiguration) -> ResolvedFraNpv:
    """Future standard term index FRA; payment at value date, no historical fixing."""
    if (not isinstance(contract, AdvanceFraContract) or not isinstance(configuration, MarketConfiguration)
            or not isinstance(context, ValuationContext) or not isinstance(market, MarketInputs)):
        raise TypeError("typed advance FRA and market configuration required")
    if market.index_conventions:
        raise UnsupportedAnalyticsError("FRA AAD does not yet propagate configured index conventions")
    index_spec = resolve_index(contract.index)
    if index_spec.overnight or context.base_currency != contract.currency:
        raise UnsupportedAnalyticsError("FRA AAD supports term IBOR and trade-currency NPV only")
    index = make_index(contract.index)
    start = _qdate(contract.start)
    if not index.fixingCalendar().isBusinessDay(start):
        raise UnsupportedAnalyticsError("FRA value date must be an index business day")
    fixing = index.fixingDate(start)
    end = index.fixingCalendar().adjust(_qdate(contract.end), index.businessDayConvention())
    if index.valueDate(fixing) != start or index.maturityDate(start) != end:
        raise UnsupportedAnalyticsError("FRA dates must match one named index value/maturity period")
    if _pydate(fixing) <= context.asof:
        raise UnsupportedAnalyticsError("FRA AAD requires strictly future fixing")
    accrual = index.dayCounter().yearFraction(start, end)
    bindings = (
        CurveBinding(contract.currency, "discount", configuration.discount_curves[contract.currency]),
        CurveBinding(contract.currency, "projection", configuration.projection_curves[contract.index], contract.index),
    )
    selection, geometry, times, rates = prepare_physical_curves(
        context, market, configuration.configuration_id, bindings)
    discount, forward = (geometry[b.curve_id] for b in bindings)
    adjusted_end = _pydate(end)
    return ResolvedFraNpv(selection, contract, times, rates, tuple(geometry.values()),
                           _pydate(fixing), adjusted_end, accrual, discount.point(contract.start),
                           forward.point(contract.start), forward.point(adjusted_end))


def prepare_fx_forward_npv(trade: FXForward, context: ValuationContext,
                           market: MarketInputs, configuration: MarketConfiguration,
                           *, settlement_date: date, spot: FxSpotQuote) -> ResolvedFxForwardNpv:
    """Explicit deliverable date and a single observed spot; no triangulation."""
    if (not isinstance(trade, FXForward) or not isinstance(configuration, MarketConfiguration)
            or not isinstance(context, ValuationContext) or not isinstance(market, MarketInputs)):
        raise TypeError("typed deliverable FX forward and market configuration required")
    currencies = {trade.bought_currency, trade.sold_currency}
    if context.base_currency not in currencies:
        raise UnsupportedAnalyticsError("FX forward AAD supports pair-local reporting currency only")
    if not isinstance(spot, FxSpotQuote) or {spot.base_currency, spot.quote_currency} != currencies:
        raise ValueError("explicit spot quote must cover precisely the two delivery currencies")
    if spot.asof != context.asof:
        raise ValueError("spot quote asof differs from valuation date")
    if type(settlement_date) is not date or min(settlement_date, trade.maturity) <= context.asof:
        raise UnsupportedAnalyticsError("FX forward AAD supports future deliveries only")
    bindings = tuple(CurveBinding(ccy, "discount", configuration.discount_curves[ccy])
                     for ccy in (trade.bought_currency, trade.sold_currency))
    selection, geometry, times, rates = prepare_physical_curves(
        context, market, configuration.configuration_id, bindings,
        extra_definitions=(spot.definition,))
    bought, sold = (geometry[b.curve_id] for b in bindings)
    return ResolvedFxForwardNpv(selection, trade, settlement_date, spot, times, rates,
                                 tuple(geometry.values()), bought.point(settlement_date),
                                 sold.point(settlement_date))
