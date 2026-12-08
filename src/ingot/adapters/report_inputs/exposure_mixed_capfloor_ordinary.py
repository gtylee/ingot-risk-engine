"""Today's-market NPV/cashflow rows for a source mixed cap/floor and IRS portfolio."""
from __future__ import annotations

from pathlib import Path

from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.ore_swap_portfolio import parse_global_fixings
from ingot.adapters.product_inputs.exposure_capfloor_terms import compile_mixed_capfloor_portfolio
from ingot.adapters.market_inputs.exposure_capfloor_surface import resolve_exposure_optionlets
from ingot.adapters.report_inputs.exposure_local_swap_reports import price_local_exposure_swaps
from ingot.capfloor import CapFloorMarket, price_capfloor
from ingot.domain import ValuationContext
from ingot.errors import UnsupportedInputError
from ingot.market import compile_capfloor_contracts
from ingot.market_types import BuiltMarket
from ingot.ore_definitions.npv import parse_npv_report_config
from ingot.reports.ore_cashflow import OreCashflowReportRow, OreCashflowNumberFormat, render_ore_cashflow_report
from ingot.reports.ore_csv_schema import _maturity_time
from ingot.reports.ore_npv import OreNpvReportRow, OreNpvNumberFormat, render_ore_npv_report


def build_mixed_capfloor_ordinary_artifacts(source, *, assembly=None):
    """Compose existing deterministic pricing, never use simulated t0 marks."""
    assembly = assembly or assemble_exposure_market(source,include_simulation_index_curves=True)
    if assembly.entrypoint != Path(source).resolve():
        raise UnsupportedInputError("mixed ordinary market differs from source entrypoint")
    result = compile_mixed_capfloor_portfolio(assembly)
    selected = resolve_exposure_optionlets(assembly,result.path_contracts)
    role = assembly.roles["pricing"]
    context = ValuationContext(assembly.asof,assembly.report_request.base_currency)
    source_surfaces = {name:surface.ordinary_surface() for name,surface in selected.items()}
    cap_market = CapFloorMarket(source_surfaces,{name:surf.provenance for name,surf in source_surfaces.items()})
    history = parse_global_fixings(assembly.source_files["fixingDataFile"].read_text())
    overrides = {cap.index_name:cap.index_override for cap in result.path_contracts if cap.index_override is not None}
    market = BuiltMarket(context.asof,context.base_currency,role.discount_curves,role.index_curves,
        {(name[:3],name[3:]):spot for name,spot in role.fx_spots.items()},history,{},overrides)
    terms = compile_capfloor_contracts(context,result.caps,index_overrides=overrides)
    npv, flows = [], []
    for trade, contract in zip(result.caps,terms):
        if any(row.pay_date <= context.asof for row in contract.optionlets):
            raise UnsupportedInputError("mixed cap/floor ordinary reports do not yet represent settled coupons")
        value = price_capfloor(context,contract,market,cap_market,source_coupon_mode=True)
        maturity = max(row.pay_date for row in contract.optionlets)
        npv.append(OreNpvReportRow(trade.trade_id,"CapFloor",maturity,_maturity_time(context.asof,maturity),
            value.npv_local,trade.currency,value.npv_base,context.base_currency,trade.notional,trade.currency,
            trade.notional*value.fx_to_base,trade.netting_set,trade.counterparty))
        for row in value.optionlets:
            projected = row.fixing_date > context.asof
            if row.coupon_start < context.asof:
                raise UnsupportedInputError("mixed cap/floor ordinary reports do not yet represent accrued optionlets")
            flows.append(OreCashflowReportRow(trade.trade_id,"CapFloor",row.optionlet_no,0,row.pay_date,
                "InterestProjected" if projected else "Interest",row.amount,trade.currency,row.option_rate,
                row.coupon_accrual,row.coupon_start,row.coupon_end,0.,row.fixing_date,row.fixing_value,
                row.position*row.notional,row.discount_factor,row.present_value,value.fx_to_base,
                row.present_value*value.fx_to_base,context.base_currency,
                floor_strike=row.strike if trade.option_type=="floor" else None,
                cap_strike=row.strike if trade.option_type=="cap" else None,
                floor_volatility=row.volatility if projected and trade.option_type=="floor" else None,
                cap_volatility=row.volatility if projected and trade.option_type=="cap" else None))
    local=price_local_exposure_swaps(assembly,result.swaps)
    npv.extend(local.npv);flows.extend(local.cashflows)
    active=assembly.report_request.active_by_name
    reports, statuses={}, []
    def add(name,analytic,content,count):
        if name in reports:
            raise UnsupportedInputError("mixed cap/floor report filenames collide")
        reports[name]=content
        statuses.append({"name":analytic,"analytic":analytic,"requested":True,"status":"COMPLETE",
                         "output_files":(name,),"row_count":count,"blockers":()})
    add(active["npv"].parameter("outputFileName","npv.csv"),"npv",render_ore_npv_report(
        sorted(npv,key=lambda x:x.trade_id),number_format=OreNpvNumberFormat.SOURCE_FIXED),len(npv))
    if "cashflow" in active:
        add(active["cashflow"].parameter("outputFileName","flows.csv"),"cashflow",render_ore_cashflow_report(
            sorted(flows,key=lambda x:(x.trade_id,x.leg_no,x.cashflow_no)),
            number_format=OreCashflowNumberFormat.SOURCE_FIXED),len(flows))
    if parse_npv_report_config(assembly.entrypoint).additional_results:
        statuses.append({"name":"additional_results","analytic":"npv","requested":True,"status":"UNSUPPORTED",
                         "output_files":(),"row_count":None,"blockers":("mixed cap/floor additional results are outside scope",)})
    for analytic in set(active)-{"npv","cashflow","simulation","xva"}:
        statuses.append({"name":analytic,"analytic":analytic,"requested":True,"status":"UNSUPPORTED",
                         "output_files":(),"row_count":None,"blockers":("mixed cap/floor report analytic is outside scope",)})
    assembly.assert_sources_unchanged()
    return reports,tuple(statuses),tuple(active)


def build_mixed_capfloor_cli_artifacts(source):
    """Publish both today-market and path reports from ONE resolved source run."""
    from ingot.adapters.report_inputs.exposure_linear_lgm_xva import build_original_exposure_linear_lgm_xva
    from ingot.adapters.report_inputs.exposure_linear_cli_artifacts import build_linear_cli_path_artifacts

    run = build_original_exposure_linear_lgm_xva(source)
    assembly = run.source.assembly
    ordinary, artifacts, active = build_mixed_capfloor_ordinary_artifacts(source, assembly=assembly)
    computed, path_artifacts = build_linear_cli_path_artifacts(source, run=run)
    if set(ordinary) & set(computed):
        raise UnsupportedInputError("mixed ordinary and path report filenames collide")
    assembly.assert_sources_unchanged()
    return {**ordinary, **computed}, (*artifacts, *path_artifacts), active
