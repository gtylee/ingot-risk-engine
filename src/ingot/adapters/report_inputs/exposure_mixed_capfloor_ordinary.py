"""Today's-market NPV/cashflow rows for a source mixed cap/floor and IRS portfolio."""
from __future__ import annotations

from pathlib import Path

from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.product_inputs.exposure_capfloor_terms import compile_mixed_capfloor_portfolio
from ingot.adapters.market_inputs.exposure_capfloor_surface import resolve_exposure_optionlets
from ingot.adapters.report_inputs.exposure_local_swap_reports import price_local_exposure_swaps
from ingot.capfloor import CapFloorMarket, price_capfloor
from ingot.domain import ValuationContext
from ingot.conventions.daycounts import year_fraction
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
    selected = resolve_exposure_optionlets(assembly,result.capfloor.path_contracts)
    role = assembly.roles["pricing"]
    context = ValuationContext(assembly.asof,assembly.report_request.base_currency)
    source_surfaces = {name:surface.ordinary_surface() for name,surface in selected.items()}
    cap_market = CapFloorMarket(source_surfaces,{name:surf.provenance for name,surf in source_surfaces.items()})
    history = result.capfloor.observed_fixings
    overrides = {cap.index_name:cap.index_override for cap in result.capfloor.path_contracts if cap.index_override is not None}
    market = BuiltMarket(context.asof,context.base_currency,role.discount_curves,role.index_curves,
        {(name[:3],name[3:]):spot for name,spot in role.fx_spots.items()},history,{},overrides)
    npv, flows = [], []
    for components in result.capfloor.caps:
        trade = components[0]
        terms = compile_capfloor_contracts(context, components, index_overrides=overrides)
        prices = {
            component.option_type: price_capfloor(context, contract, market, cap_market,
                                                  source_coupon_mode=True, exclude_settled=True)
            for component,contract in zip(components, terms)
        }
        reference = prices[trade.option_type]
        if not reference.optionlets:
            raise UnsupportedInputError("mixed cap/floor requires remaining payable optionlets")
        collar = len(components) == 2
        value_local = (prices["cap"].npv_local - prices["floor"].npv_local
                       if collar else reference.npv_local)
        maturity = max(row.pay_date for row in terms[0].optionlets)
        npv.append(OreNpvReportRow(trade.trade_id,"CapFloor",maturity,_maturity_time(context.asof,maturity),
            value_local,trade.currency,value_local*reference.fx_to_base,context.base_currency,
            trade.notional,trade.currency,trade.notional*reference.fx_to_base,trade.netting_set,trade.counterparty))
        rows_by_kind = {kind:{row.optionlet_no:row for row in value.optionlets}
                        for kind,value in prices.items()}
        if any(set(rows) != set(rows_by_kind[trade.option_type]) for rows in rows_by_kind.values()):
            raise UnsupportedInputError("mixed cap/floor optionlet components disagree on periods")
        for row in reference.optionlets:
            cap = rows_by_kind.get("cap", {}).get(row.optionlet_no)
            floor = rows_by_kind.get("floor", {}).get(row.optionlet_no)
            # Native collar uses stripped floor-minus-cap coupon cashflows;
            # its payer swap instrument applies the opposite sign to NPV.
            coupon = (floor.option_rate - cap.option_rate if collar else row.option_rate)
            amount = row.position*row.notional*row.coupon_accrual*coupon
            pv = amount*row.discount_factor
            accrued = 0.0
            if row.coupon_start < context.asof < row.coupon_end:
                elapsed = year_fraction(trade.coupon_day_count, row.coupon_start, context.asof)
                accrued = row.position*row.notional*coupon*elapsed
            projected = row.fixing_date > context.asof
            flows.append(OreCashflowReportRow(trade.trade_id,"CapFloor",row.optionlet_no,0,row.pay_date,
                "InterestProjected" if projected else "Interest",amount,trade.currency,coupon,
                row.coupon_accrual,row.coupon_start,row.coupon_end,accrued,row.fixing_date,row.fixing_value,
                row.position*row.notional,row.discount_factor,pv,reference.fx_to_base,
                pv*reference.fx_to_base,context.base_currency,
                floor_strike=None if floor is None else floor.strike,
                cap_strike=None if cap is None else cap.strike,
                floor_volatility=floor.volatility if projected and floor is not None else None,
                cap_volatility=cap.volatility if projected and cap is not None else None))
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
