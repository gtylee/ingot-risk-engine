"""Independent ordinary swap pricing reports from selected raw source curves."""
from __future__ import annotations

from ingot.adapters.scenario_inputs.ore_mpor_predecessor import OreMporPredecessorRun
from ingot.adapters.scenario_inputs.ore_mpor_swaps import OreMporSwapPortfolio
from ingot.conventions.daycounts import year_fraction
from ingot.errors import UnsupportedInputError
from ingot.scenario_pricing.lgm_swap_paths import _coupon_period
from ingot.reports.ore_cashflow import OreCashflowNumberFormat, OreCashflowReportRow, render_ore_cashflow_report
from ingot.reports.ore_npv import OreNpvNumberFormat, OreNpvReportRow, render_ore_npv_report
from ingot.reports.ore_csv_schema import _maturity_time


def render_mpor_ordinary_reports(run: OreMporPredecessorRun, portfolio: OreMporSwapPortfolio,
                                 *, npv_filename: str, flow_filename: str) -> dict[str,str]:
    """Render ordinary pricing NPV and future coupon flows using raw role curves."""
    if npv_filename.casefold() == flow_filename.casefold():
        raise UnsupportedInputError('source NPV and cashflow report names collide')
    market = run.pricing_market
    asof = run.source.asof
    role = run.source.market_roles['pricing']
    local_pv = {trade.trade_id:0. for trade in portfolio.trades}
    flows = []
    def fx(code):
        return (1. if code == market.measure_currency else
                float(market.fx_spot(code, market.measure_currency, asof)[0]))
    for flow in sorted(portfolio.cashflows, key=lambda item:(item.trade_id,item.leg_no,item.cashflow_no)):
        if flow.pay_date <= asof:
            continue
        discount = market.discount_curves[flow.currency]
        if role.objects['DiscountingCurves'].values.get(flow.currency) != discount.reference:
            raise UnsupportedInputError('ordinary source discount role differs from predecessor market')
        if flow.fixed_rate is not None:
            rate, fixing = flow.fixed_rate, None
        else:
            projection = market.projection_curves[flow.index]
            if role.objects['IndexForwardingCurves'].values.get(flow.index) != projection.reference:
                raise UnsupportedInputError('ordinary source projection role differs from predecessor market')
            if flow.fixing_date <= asof:
                fixing = portfolio.observed_fixings[(flow.index,flow.fixing_date)]
            else:
                period = _coupon_period(portfolio.ibor_indices[flow.index],flow,
                                        portfolio.fixing_days_by_leg[(flow.trade_id,flow.leg_no)])
                fixing = (projection.curve.discount_at_date(period.value_date) /
                          projection.curve.discount_at_date(period.maturity_date)-1.)/period.accrual
            rate = fixing + flow.spread
        signed = -1. if flow.payer else 1.
        amount = signed*flow.notional*flow.accrual*rate
        accrued = (signed*flow.notional*rate*year_fraction(flow.coupon_day_count,flow.accrual_start,
                                    min(asof,flow.accrual_end)) if asof > flow.accrual_start else 0.)
        df = discount.curve.discount_at_date(flow.pay_date)
        pv = amount*df
        local_pv[flow.trade_id] += pv
        local_fx = fx(flow.currency)
        flow_type = 'InterestProjected' if fixing is not None and flow.fixing_date > asof else 'Interest'
        flows.append(OreCashflowReportRow(flow.trade_id,'Swap',flow.cashflow_no,flow.leg_no,
             flow.pay_date,flow_type,amount,flow.currency,rate,flow.accrual,flow.accrual_start,
             flow.accrual_end,accrued,flow.fixing_date if fixing is not None else None,fixing,
             flow.notional,df,pv,local_fx,pv*local_fx,market.measure_currency))
    npvs=[]
    for trade in sorted(portfolio.trades,key=lambda t:t.trade_id):
        leg=trade.legs[0]
        maturity=max(flow.pay_date for flow in portfolio.cashflows if flow.trade_id==trade.trade_id)
        value=local_pv[trade.trade_id]; local_fx=fx(leg.currency)
        npvs.append(OreNpvReportRow(trade.trade_id,'Swap',maturity,_maturity_time(asof,maturity),
            value,leg.currency,value*local_fx,market.measure_currency,leg.notional,leg.currency,
            leg.notional*local_fx,trade.netting_set,trade.counterparty))
    return {npv_filename:render_ore_npv_report(npvs,number_format=OreNpvNumberFormat.SOURCE_FIXED),
            flow_filename:render_ore_cashflow_report(flows,number_format=OreCashflowNumberFormat.SOURCE_FIXED)}
