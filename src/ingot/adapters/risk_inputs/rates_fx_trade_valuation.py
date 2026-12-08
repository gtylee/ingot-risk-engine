"""Prepare and value the explicit linear rates/FX market risk instruments."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Mapping

import QuantLib as ql

from ingot.cashflows.ibor import ql_ibor_coupon_projection_period
from ingot.cashflows.schedules import ScheduleTerms, compile_schedule
from ingot.conventions.indices import IndexOverrideSpec, make_index
from ingot.domain import FXForward, Swap
from ingot.market.fx import fx_spot_conversion_factor, fx_spot_conversion_path_factor
from ingot.market_types import BuiltMarket
from ingot.sensitivity.types import UnsupportedSensitivityError


def _qd(day: date) -> ql.Date:
    return ql.Date(day.day, day.month, day.year)


def _day(qd: ql.Date) -> date:
    return date(qd.year(), qd.month(), qd.dayOfMonth())


@dataclass(frozen=True, slots=True)
class PreparedRiskCoupon:
    currency: str
    payment: ql.Date
    signed_notional_accrual: float
    rate: float
    index: str | None = None
    fixing: date | None = None
    value_date: ql.Date | None = None
    end_date: ql.Date | None = None
    index_accrual: float | None = None


@dataclass(frozen=True, slots=True)
class PreparedRiskTrade:
    trade_id: str
    currency: str
    coupons: tuple[PreparedRiskCoupon, ...] = ()
    exchange: FXForward | None = None
    maturity: ql.Date | None = None


def prepare_risk_trade(
    trade: Swap | FXForward, *, overrides: Mapping[str, IndexOverrideSpec],
    at_par: bool, fx_settlements: Mapping[str, date],
) -> PreparedRiskTrade:
    if isinstance(trade, FXForward):
        return PreparedRiskTrade(trade.trade_id, trade.sold_currency,
                                 exchange=trade, maturity=_qd(fx_settlements[trade.trade_id]))
    currencies = {leg.currency for leg in trade.legs}
    if len(currencies) != 1:
        raise UnsupportedSensitivityError("risk swap requires one explicit local currency")
    rows = []
    for leg in trade.legs:
        schedule = compile_schedule(ScheduleTerms(
            leg.start, leg.end, leg.tenor, leg.calendar, leg.convention, leg.term_convention,
            leg.schedule_rule, leg.end_of_month, leg.payment_lag, leg.payment_calendar,
            leg.payment_convention, leg.day_count, leg.notional, leg.payer,
            fixed_rate=leg.fixed_rate, index_name=leg.index, spread=leg.spread,
            first_date=leg.first_date, next_to_last_date=leg.next_to_last_date,
            fixing_days=leg.fixing_days if leg.fixing_days_explicit else None))
        if leg.index:
            index = make_index(leg.index, override=overrides.get(leg.index))
            if isinstance(index, ql.OvernightIndex):
                raise UnsupportedSensitivityError("risk term-swap evaluator does not support overnight coupons")
        else:
            index = None
        for coupon in schedule:
            signed_notional = coupon.notional * coupon.coupon_accrual * (-1 if coupon.payer else 1)
            if index is None:
                rows.append(PreparedRiskCoupon(leg.currency, _qd(coupon.payment_date),
                                               signed_notional, coupon.fixed_rate))
                continue
            fixing_days = leg.fixing_days if leg.fixing_days_explicit else index.fixingDays()
            day = index.fixingCalendar().advance(_qd(coupon.accrual_start), -fixing_days, ql.Days)
            start, end, accrual = ql_ibor_coupon_projection_period(
                index, day, _qd(coupon.accrual_end), fixing_days=fixing_days, at_par=at_par)
            rows.append(PreparedRiskCoupon(
                leg.currency, _qd(coupon.payment_date), signed_notional, coupon.spread,
                leg.index, _day(day), start, end, accrual))
    return PreparedRiskTrade(trade.trade_id, currencies.pop(), tuple(rows))


def value_prepared_risk_trade(trade: PreparedRiskTrade, market: BuiltMarket) -> float:
    """Value a prepared plain swap or deliverable forward in reporting currency."""
    def to_base(ccy: str) -> float:
        return fx_spot_conversion_factor(market.fx_spots_asof, ccy, market.base_currency)
    if trade.exchange is not None:
        exchange = trade.exchange
        bought_pv = exchange.bought_amount * market.discount_curves[exchange.bought_currency].discount(trade.maturity)
        sold_pv = exchange.sold_amount * market.discount_curves[exchange.sold_currency].discount(trade.maturity)
        if market.base_currency in (exchange.bought_currency, exchange.sold_currency):
            return bought_pv * to_base(exchange.bought_currency) - sold_pv * to_base(exchange.sold_currency)
        traded_spot = fx_spot_conversion_path_factor(
            market.fx_spots_asof, exchange.bought_currency, exchange.sold_currency)
        return (bought_pv * traded_spot - sold_pv) * to_base(exchange.sold_currency)
    local = 0.0
    asof = _qd(market.asof)
    for row in trade.coupons:
        if row.payment <= asof:
            continue
        rate = row.rate
        if row.index is not None:
            fixing = market.fixings.get((row.index, row.fixing)) if row.fixing <= market.asof else None
            if fixing is None:
                if row.fixing < market.asof:
                    raise UnsupportedSensitivityError("missing historical term swap risk fixing")
                forward = market.forwarding_curves[row.index]
                fixing = (forward.discount(row.value_date) / forward.discount(row.end_date) - 1) / row.index_accrual
            rate += fixing
        local += row.signed_notional_accrual * rate * market.discount_curves[row.currency].discount(row.payment)
    return local * to_base(trade.currency)
