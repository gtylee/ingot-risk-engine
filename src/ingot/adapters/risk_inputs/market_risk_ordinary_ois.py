"""Narrow ordinary valuation for a plain same-currency term/OIS swap."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.risk_inputs.market_risk_basis_swaps import _geared_leg, _prepare
from ingot.adapters.risk_inputs.market_risk_scope import _parameters, _safe_input_file
from ingot.adapters.risk_inputs.ore_market import _coupon_policy
from ingot.cashflows.amounts import signed_coupon_amount
from ingot.cashflows.schedules import ScheduleTerms, compile_schedule
from ingot.conventions.indices import make_index
from ingot.domain import CompiledCashflow, PricedCashflow, Swap, TradeValuation
from ingot.market.fx import fx_spot_conversion_factor
from ingot.market_types import BuiltMarket
from ingot.sensitivity.types import UnsupportedSensitivityError


def _portfolio_path(entrypoint: Path, input_dir: Path) -> Path:
    setup = _parameters(ET.parse(entrypoint).getroot().find("./Setup"), "Setup")
    return _safe_input_file(input_dir, setup.get("portfolioFile", ""), "ordinary portfolio")


def price_plain_floating_coupons(trade_id, leg_no, leg, gearing, in_arrears, market, at_par):
    """Price represented scalar term/overnight coupon legs and retain report coordinates."""
    terms = ScheduleTerms(
        leg.start, leg.end, leg.tenor, leg.calendar, leg.convention,
        leg.term_convention, leg.schedule_rule, leg.end_of_month,
        leg.payment_lag, leg.payment_calendar, leg.payment_convention,
        leg.day_count, leg.notional, leg.payer, index_name=leg.index,
        spread=leg.spread, first_date=leg.first_date,
        next_to_last_date=leg.next_to_last_date,
    )
    schedule = tuple(row for row in compile_schedule(terms) if row.payment_date > market.asof)
    coupons = _prepare(leg, gearing, in_arrears, market, at_par)
    if len(schedule) != len(coupons):
        raise UnsupportedSensitivityError("ordinary OIS schedule and prepared coupon rows differ")
    index = make_index(leg.index, override=market.index_overrides.get(leg.index))
    fx = fx_spot_conversion_factor(market.fx_spots_asof, leg.currency, market.base_currency)
    flows = []
    for cashflow_no, (coupon, scheduled) in enumerate(zip(coupons, schedule), 1):
        projection = market.forwarding_curves[coupon.index]
        if coupon.overnight:
            forward_factor = (1.0 if coupon.start == coupon.end else
                              projection.discount(coupon.start) / projection.discount(coupon.end))
            fixing_value = (coupon.historical_compound_factor * forward_factor - 1.0) / coupon.index_accrual
            fixing_date = index.fixingCalendar().adjust(
                ql.Date.from_date(scheduled.accrual_start) - 1, ql.Preceding).to_date()
        else:
            fixing_date = coupon.fixing
            fixing_value = market.fixings.get((coupon.index, fixing_date))
            if fixing_value is None:
                if fixing_date < market.asof:
                    raise UnsupportedSensitivityError("ordinary OIS route lacks a historical term fixing")
                fixing_value = (projection.discount(coupon.start) / projection.discount(coupon.end) - 1.0) / coupon.index_accrual
        rate = coupon.gearing * fixing_value + coupon.spread
        amount = signed_coupon_amount(coupon.notional, coupon.coupon_accrual, rate, coupon.payer)
        discount = market.discount_curves[coupon.currency].discount(coupon.payment)
        pv = amount * discount
        flow = CompiledCashflow(
            trade_id, leg_no, cashflow_no, scheduled.payment_date,
            scheduled.accrual_start, scheduled.accrual_end, coupon.coupon_accrual,
            coupon.notional, rate, coupon.payer, coupon.currency, discount,
            fixing_date, fixing_value, fx,
        )
        flows.append(PricedCashflow(flow, amount, pv, pv * fx))
    return tuple(flows)


def price_plain_ordinary_ois(
    entrypoint: Path,
    input_dir: Path,
    market: BuiltMarket,
    trades: tuple[Swap, ...],
) -> tuple[tuple[PricedCashflow, ...], tuple[TradeValuation, ...], dict[str, float]]:
    """Value only source-selected, un-geared same-currency term/OIS swaps.

    Overnight coupons use the existing typed basis-swap preparation and value
    kernels. This adapter adds the ordinary report coordinates and signed
    cashflows for the one source shape admitted by the selector.
    """
    if not trades:
        return (), (), {}
    portfolio_path = _portfolio_path(entrypoint, input_dir)
    raw_portfolio = ET.parse(portfolio_path).getroot()
    raw_by_id = {node.get("id"): node for node in raw_portfolio.findall("./Trade")}
    at_par = _coupon_policy(entrypoint, "useAtParCouponsTrades")
    all_flows: list[PricedCashflow] = []
    valuations: list[TradeValuation] = []
    npvs: dict[str, float] = {}
    for trade in trades:
        raw = raw_by_id.get(trade.trade_id)
        raw_legs = raw.findall("./SwapData/LegData") if raw is not None else []
        if (raw is None or len(raw_legs) != 2 or len(trade.legs) != 2
                or len({leg.currency for leg in trade.legs}) != 1
                or any(leg.leg_type != "float" for leg in trade.legs)):
            raise UnsupportedSensitivityError("ordinary OIS route requires the selected plain term/OIS source swap")
        trade_flows = []
        for leg_no, raw_leg in enumerate(raw_legs):
            leg, gearing, in_arrears = _geared_leg(raw_leg)
            if gearing != 1.0:
                raise UnsupportedSensitivityError("ordinary OIS route rejects explicit non-unit gearing")
            trade_flows.extend(price_plain_floating_coupons(
                trade.trade_id, leg_no, leg, gearing, in_arrears, market, at_par))
        if not trade_flows:
            raise UnsupportedSensitivityError("ordinary OIS route produced no future coupon cashflows")
        pv_local = 0.0
        for flow in trade_flows:
            pv_local += flow.present_value
        maturity = max(flow.flow.pay_date for flow in trade_flows)
        fx = trade_flows[0].flow.fx_to_base
        npv_base = pv_local * fx
        notional = trade.legs[0].notional
        notional_currency = trade.legs[0].currency
        notional_fx = fx_spot_conversion_factor(market.fx_spots_asof, notional_currency, market.base_currency)
        valuations.append(TradeValuation(
            trade.trade_id, pv_local, notional_currency, npv_base,
            notional, notional_currency, notional * notional_fx, maturity,
        ))
        npvs[trade.trade_id] = npv_base
        all_flows.extend(trade_flows)
    return tuple(all_flows), tuple(valuations), npvs


__all__ = ["price_plain_floating_coupons", "price_plain_ordinary_ois"]
