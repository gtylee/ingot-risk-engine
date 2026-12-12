"""Ordinary ORE CLI bundle for a bounded deterministic equity portfolio."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

from ingot.adapters.report_inputs.equity_linear_market import EquityLinearMarket, read_equity_linear_market
from ingot.adapters.report_inputs.equity_linear_risk import read_equity_linear_risk
from ingot.adapters.report_inputs.equity_linear_source import EquityLinearTrade, read_equity_linear_source
from ingot.conventions.daycounts import year_fraction
from ingot.domain.equity_forward import EquityForwardContract
from ingot.market.equity_option import (
    EquityBlackVolatilityPoint, EquityOptionMarket, equity_discount_factor,
)
from ingot.market_graph.cache import stable_digest
from ingot.products.equity_forward import price_equity_forward
from ingot.products.equity_option import price_equity_option
from ingot.reports.native_market_risk import (
    NativeRateFxTradeRisk, render_native_rate_fx_scenarios, render_native_rate_fx_sensitivities,
    render_native_risk_factor_configuration,
)
from ingot.reports.ore_cashflow import OreCashflowNumberFormat, OreCashflowReportRow, render_ore_cashflow_report
from ingot.reports.ore_npv import OreNpvNumberFormat, OreNpvReportRow, render_ore_npv_report
from ingot.sensitivity.repricing import ScenarioValuation, reprice_factor_sensitivities


@dataclass(frozen=True, slots=True)
class _LegValue:
    day: date
    flow_type: str
    amount: float
    discount_factor: float
    pv: float


@dataclass(frozen=True, slots=True)
class _TradeValue:
    npv: float
    flows: tuple[_LegValue, ...] = ()


def _price(trade: EquityLinearTrade, market: EquityLinearMarket, *,
           spot, payment, forecast, dividend, vol: float) -> _TradeValue:
    contract = trade.contract
    if isinstance(contract, EquityForwardContract):
        return _TradeValue(price_equity_forward(
            contract, spot=spot, forecast_curve=forecast, dividend_curve=dividend, payment_curve=payment))
    point = EquityBlackVolatilityPoint(
        quote_id=market.vol_quote, underlying_id=contract.underlying_id,
        currency=contract.currency, asof=market.source.asof, expiry=contract.expiry,
        strike=contract.strike, volatility=vol, day_count="A365F")
    selected = EquityOptionMarket(
        configuration_id="ore-equity-linear", spot=spot, discount_curve=payment,
        dividend_curve=dividend, volatility=point, provenance=market.source.provenance,
        forecast_curve=forecast)
    value = price_equity_option(contract, selected)
    df = value.market.discount_factor
    expected = _LegValue(contract.expiry, "ExpectedFlow", value.npv / df, df, value.npv)
    if trade.premium_date is None:
        return _TradeValue(value.npv, (expected,))
    premium_df = equity_discount_factor(payment, trade.premium_date)
    amount = -contract.position * trade.premium
    premium = _LegValue(trade.premium_date, "Premium", amount, premium_df, amount * premium_df)
    return _TradeValue(value.npv + premium.pv, (expected, premium))


def _npv_row(trade, value, asof, currency):
    contract = trade.contract
    notional = contract.strike * contract.quantity
    return OreNpvReportRow(
        trade_id=contract.trade_id, trade_type=trade.trade_type, maturity=trade.maturity,
        maturity_time=year_fraction("A365F", asof, trade.maturity),
        npv_local=value.npv, npv_currency=currency, npv_base=value.npv, base_currency=currency,
        notional=notional, notional_currency=currency, notional_base=notional,
        netting_set=contract.netting_set, counterparty=contract.counterparty)


def _cashflow_row(trade, flow, currency):
    return OreCashflowReportRow(
        trade_id=trade.contract.trade_id, trade_type=trade.trade_type, cashflow_no=1, leg_no=0,
        payment_date=flow.day, flow_type=flow.flow_type, amount=flow.amount, currency=currency,
        coupon=None, accrual=None, accrual_start=None, accrual_end=None, accrued_amount=None,
        fixing_date=None, fixing_value=None, notional=None, discount_factor=flow.discount_factor,
        present_value=flow.pv, fx_rate_local_to_base=1.0, present_value_base=flow.pv, base_currency=currency)


def build_equity_linear_bundle(path: Path, make_bundle):
    capability = "equity_linear_deterministic"
    source = read_equity_linear_source(path)
    market = read_equity_linear_market(source)
    currency = source.currency
    reports, artifacts = {}, []

    def add_report(name, text, analytic=None):
        nickname = source.reports[name]
        reports[nickname] = text
        artifacts.append({
            "name": name, "analytic": analytic or name, "requested": True, "status": "COMPLETE",
            "output_files": (nickname,), "row_count": len(text.splitlines()) - 1, "blockers": (),
        })

    values = tuple(_price(trade, market, spot=market.spot_at(market.spot),
                          payment=market.pay_curve, forecast=market.forecast_curve,
                          dividend=market.dividend_curve, vol=market.vol)
                   for trade in source.trades)
    add_report("npv", render_ore_npv_report((
        _npv_row(trade, value, source.asof, currency)
        for trade, value in zip(source.trades, values, strict=True)
    ), number_format=OreNpvNumberFormat.SOURCE_FIXED))
    if "cashflow" in source.reports:
        add_report("cashflow", render_ore_cashflow_report((
            _cashflow_row(trade, flow, currency)
            for trade, value in zip(source.trades, values, strict=True) for flow in value.flows
        ), number_format=OreCashflowNumberFormat.SOURCE_FIXED))

    if "sensitivity" in source.reports:
        risks = []
        risk = read_equity_linear_risk(market)
        for trade, ordinary in zip(source.trades, values, strict=True):
            def evaluate(nodes):
                vol_key = risk.vol_by_expiry.get(trade.maturity) if trade.trade_type == "EquityOption" else None
                value = _price(
                    trade, market, spot=market.spot_at(nodes[risk.spot_key]),
                    payment=risk.pay_axis.with_nodes(nodes, risk.values),
                    forecast=risk.forecast_axis.with_nodes(nodes, risk.values),
                    dividend=risk.dividend_axis.with_nodes(nodes, risk.values),
                    vol=nodes[vol_key] if vol_key is not None else market.vol)
                return ScenarioValuation(value.npv, stable_digest((source.provenance, tuple(nodes.values()))),
                                         rebuilt=1)

            report = reprice_factor_sensitivities(
                shifts=risk.shifts, base_values=risk.values, compute_gamma=True, evaluate=evaluate)
            if report.base_npv != ordinary.npv:
                raise ArithmeticError("unbumped equity sensitivity state differs from ordinary pricing")
            risks.append(NativeRateFxTradeRisk(
                trade.contract.trade_id, currency, 1.0, report,
                {factor.shift.key: factor.delta_pnl for factor in report.factors}))
        add_report("sensitivity", render_native_rate_fx_sensitivities(
            tuple(risks), currency, source.threshold, par=False))
        add_report("scenario", render_native_rate_fx_scenarios(
            tuple(risks), source.threshold), "sensitivity")
        add_report("sensitivity_config", render_native_risk_factor_configuration(
            risks[0].result, risk.values), "sensitivity")
    source.require_current()
    return make_bundle(
        capability, path, source.analytics, reports, True,
        "single-name equity forwards and European cash options, explicit forecast/dividend/payment "
        "roles, flat ATM lognormal source, no FX conversion or XVA", artifacts)
