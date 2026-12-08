"""One ordinary report publication from source-selected product partitions."""
from __future__ import annotations

from ingot.adapters.product_inputs.exposure_capfloor_terms import compile_exposure_capfloor_partition
from ingot.adapters.product_inputs.exposure_fx_forward_partition import compile_exposure_fx_forward_partition
from ingot.adapters.product_inputs.exposure_term_swap_partition import compile_exposure_term_swap_partition
from ingot.adapters.product_inputs.exposure_ccs_partition import compile_exposure_ccs_partition
from ingot.adapters.report_inputs.exposure_ccs_partition_ordinary import price_exposure_ccs_ordinary
from ingot.adapters.product_inputs.exposure_trade_partition import ExposureTradeKind, partition_exposure_portfolio
from ingot.adapters.report_inputs.exposure_capfloor_partition_ordinary import price_exposure_capfloor_ordinary
from ingot.adapters.report_inputs.exposure_fx_forward_partition_ordinary import price_exposure_fx_forward_ordinary
from ingot.adapters.report_inputs.exposure_local_swap_reports import price_local_exposure_swaps
from ingot.adapters.report_inputs.exposure_ordinary_rows import ExposureOrdinaryRows
from ingot.adapters.scenario_inputs.exposure_fra_diagnostic import price_exposure_fra_overnight_partition
from ingot.adapters.report_inputs.exposure_fra_reports import price_exposure_fra_overnight_ordinary_rows
from ingot.errors import UnsupportedInputError
from ingot.ore_definitions.npv import parse_npv_report_config
from ingot.reports.ore_cashflow import OreCashflowNumberFormat, render_ore_cashflow_report
from ingot.reports.ore_npv import OreNpvNumberFormat, render_ore_npv_report


def _caps(assembly, ids):
    return price_exposure_capfloor_ordinary(assembly,compile_exposure_capfloor_partition(assembly,ids))


def _fx(assembly, ids):
    return price_exposure_fx_forward_ordinary(assembly,compile_exposure_fx_forward_partition(assembly,ids))


def _swaps(assembly, ids):
    rows=price_local_exposure_swaps(assembly,compile_exposure_term_swap_partition(assembly,ids))
    return ExposureOrdinaryRows(rows.npv,rows.cashflows)


def _ccs(assembly, ids):
    return price_exposure_ccs_ordinary(assembly,compile_exposure_ccs_partition(assembly,ids))


def _fra_on(assembly, ids):
    return price_exposure_fra_overnight_ordinary_rows(price_exposure_fra_overnight_partition(assembly,ids))


_ORDINARY_DISPATCH={
    ExposureTradeKind.CAPFLOOR:_caps,
    ExposureTradeKind.FX_FORWARD:_fx,
    ExposureTradeKind.TERM_SWAP:_swaps,
    ExposureTradeKind.CCS:_ccs,
    ExposureTradeKind.FRA:_fra_on,
    ExposureTradeKind.OVERNIGHT_SWAP:_fra_on,
    ExposureTradeKind.FIXED_SWAP:_fra_on,
}


def build_heterogeneous_ordinary_artifacts(assembly):
    """Merge complete ordinary typed rows before a single shared CSV publication."""
    selection=partition_exposure_portfolio(assembly)
    unsupported=selection.kinds-set(_ORDINARY_DISPATCH)
    if unsupported:
        raise UnsupportedInputError("unsupported heterogeneous ordinary families: "+
                                    ", ".join(sorted(kind.value for kind in unsupported)))
    npv,flows=[],[]
    for kind,pricer in _ORDINARY_DISPATCH.items():
        ids=selection.select(kind)
        if not ids:continue
        rows=pricer(assembly,ids)
        if {row.trade_id for row in rows.npv}!=set(ids):
            raise UnsupportedInputError("ordinary report partition differs from assigned source trade identities")
        npv.extend(rows.npv);flows.extend(rows.cashflows)
    if len(npv)!=len(selection.trade_ids) or {row.trade_id for row in npv}!=set(selection.trade_ids):
        raise UnsupportedInputError("ordinary report must price every selected trade once")
    keys={(row.trade_id,row.leg_no,row.cashflow_no) for row in flows}
    if len(keys)!=len(flows) or {row.trade_id for row in flows}!=set(selection.trade_ids):
        raise UnsupportedInputError("ordinary cashflow identities differ from complete source portfolio")
    active=assembly.report_request.active_by_name
    reports,statuses={},[]
    def add(name,analytic,content,count):
        if name in reports:
            raise UnsupportedInputError("heterogeneous report filenames collide")
        reports[name]=content
        statuses.append({"name":analytic,"analytic":analytic,"requested":True,"status":"COMPLETE",
                         "output_files":(name,),"row_count":count,"blockers":()})
    def block(name,analytic,reason):
        statuses.append({"name":name,"analytic":analytic,"requested":True,"status":"UNSUPPORTED",
                         "output_files":(),"row_count":None,"blockers":(reason,)})
    add(active["npv"].parameter("outputFileName","npv.csv"),"npv",render_ore_npv_report(
        sorted(npv,key=lambda row:row.trade_id),number_format=OreNpvNumberFormat.SOURCE_FIXED),len(npv))
    if "cashflow" in active:
        if active["cashflow"].parameter("includePastCashflows","N").strip().upper() not in {"N","FALSE","0"}:
            block("cashflow","cashflow","past source cashflows are outside the supported active-book report")
        else:
            add(active["cashflow"].parameter("outputFileName","flows.csv"),"cashflow",render_ore_cashflow_report(
                sorted(flows,key=lambda row:(row.trade_id,row.leg_no,row.cashflow_no)),
                number_format=OreCashflowNumberFormat.SOURCE_FIXED),len(flows))
    if parse_npv_report_config(assembly.entrypoint).additional_results:
        block("additional_results","npv","full heterogeneous additional results are outside scope")
    for analytic in sorted(set(active)-{"npv","cashflow","simulation","xva"}):
        block(analytic,analytic,"heterogeneous report analytic is outside scope")
    assembly.assert_sources_unchanged()
    return reports,tuple(statuses),tuple(active)


def build_heterogeneous_cli_artifacts(source):
    """Use one source calibration and path set for the complete static credit book."""
    from ingot.adapters.report_inputs.exposure_linear_lgm_xva import build_original_exposure_linear_lgm_xva
    from ingot.adapters.report_inputs.exposure_linear_cli_artifacts import build_linear_cli_path_artifacts
    run=build_original_exposure_linear_lgm_xva(source)
    assembly=run.source.assembly
    ordinary,artifacts,active=build_heterogeneous_ordinary_artifacts(assembly)
    computed,path_artifacts=build_linear_cli_path_artifacts(source,run=run)
    if set(ordinary)&set(computed):
        raise UnsupportedInputError("heterogeneous ordinary and path report filenames collide")
    assembly.assert_sources_unchanged()
    return {**ordinary,**computed},(*artifacts,*path_artifacts),active
