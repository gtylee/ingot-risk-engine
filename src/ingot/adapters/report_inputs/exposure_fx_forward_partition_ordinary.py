"""Native today-market forward report rows from source-selected FX contracts."""
from __future__ import annotations

from ingot.adapters.product_inputs.exposure_fx_forward_partition import ExposureFxForwardPartition
from ingot.adapters.report_inputs.exposure_ordinary_rows import ExposureOrdinaryRows
from ingot.domain import RunRequest, ValuationContext
from ingot.errors import UnsupportedInputError
from ingot.market.evaluation import evaluate_cashflows
from ingot.market_types import BuiltMarket
from ingot.pricing import price
from ingot.reports.ore_cashflow import OreCashflowReportRow
from ingot.reports.ore_npv import OreNpvReportRow
from ingot.reports.ore_csv_schema import _maturity_time


def price_exposure_fx_forward_ordinary(assembly, book: ExposureFxForwardPartition) -> ExposureOrdinaryRows:
    assembly.assert_sources_unchanged()
    if book.source_sha256 != assembly.source_sha256["portfolioFile"]:
        raise UnsupportedInputError("FX ordinary rows differ from source portfolio")
    role=assembly.roles["pricing"]
    files=assembly.source_files
    context=ValuationContext(assembly.asof,assembly.report_request.base_currency)
    request=RunRequest(context,book.trades,assembly.entrypoint.parent,assembly.entrypoint.parent/"Output",
        files["marketDataFile"],files["fixingDataFile"],files["curveConfigFile"],
        files["conventionsFile"],files["marketConfigFile"],role.selector.selected_configuration,{},
        fx_settlement_dates=dict(book.settlement_dates))
    discounts=role.selector.objects["DiscountingCurves"].values
    market=BuiltMarket(context.asof,context.base_currency,role.discount_curves,role.index_curves,
        {(name[:3],name[3:]):spot for name,spot in role.fx_spots.items()},{},
        {f"discount:{ccy}":{"curve_id":discounts[ccy]} for ccy in role.discount_curves})
    evaluated=evaluate_cashflows(request,(),market)
    pricing=price(context,book.trades,evaluated,market)
    by_id={item.trade_id:item for item in pricing.valuations}
    npv,flows=[],[]
    for trade,evaluation in zip(book.trades,evaluated,strict=True):
        value=by_id[trade.trade_id]
        maturity=value.maturity
        npv.append(OreNpvReportRow(
            trade.trade_id,"FxForward",maturity,_maturity_time(context.asof,maturity),
            value.npv_local,value.npv_currency,value.npv_base,context.base_currency,
            value.notional,value.notional_currency,value.notional_base,trade.netting_set,trade.counterparty))
        for leg,(currency,amount,df,fx) in enumerate((
            (trade.bought_currency,trade.bought_amount,evaluation.bought_discount_factor,evaluation.bought_fx_to_base),
            (trade.sold_currency,-trade.sold_amount,evaluation.sold_discount_factor,evaluation.sold_fx_to_base))):
            pv=amount*df
            flows.append(OreCashflowReportRow(
                trade.trade_id,"FxForward",1,leg,maturity,"Notional",amount,currency,
                None,None,None,None,None,None,None,None,df,pv,fx,pv*fx,context.base_currency))
    assembly.assert_sources_unchanged()
    return ExposureOrdinaryRows(tuple(npv),tuple(flows))
