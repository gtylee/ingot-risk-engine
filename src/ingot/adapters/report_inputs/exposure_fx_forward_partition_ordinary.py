"""Native today-market forward report rows from source-selected FX contracts."""
from __future__ import annotations

from ingot.adapters.product_inputs.exposure_fx_forward_partition import ExposureFxForwardPartition
from ingot.adapters.ore_run_paths import assembly_run_paths
from ingot.adapters.report_inputs.exposure_ordinary_rows import ExposureOrdinaryRows
from ingot.domain import RunRequest, ValuationContext
from ingot.errors import UnsupportedInputError
from ingot.market.evaluation import evaluate_cashflows
from ingot.market_types import BuiltMarket
from ingot.pricing import price
from ingot.reports.ore_cashflow import fx_forward_cashflow_rows
from ingot.reports.ore_npv import OreNpvReportRow
from ingot.reports.ore_csv_schema import _maturity_time
from ingot.ore_definitions.npv import parse_npv_report_config


def price_exposure_fx_forward_ordinary(assembly, book: ExposureFxForwardPartition) -> ExposureOrdinaryRows:
    assembly.assert_sources_unchanged()
    if book.source_sha256 != assembly.source_sha256["portfolioFile"]:
        raise UnsupportedInputError("FX ordinary rows differ from source portfolio")
    role=assembly.roles["pricing"]
    files=assembly.source_files
    context=ValuationContext(assembly.asof,assembly.report_request.base_currency)
    paths=assembly_run_paths(assembly)
    request=RunRequest(context,book.trades,paths.input_dir,paths.output_dir,
        files["marketDataFile"],files["fixingDataFile"],files["curveConfigFile"],
        files["conventionsFile"],files["marketConfigFile"],role.selector.selected_configuration,{},
        fx_settlement_dates=dict(book.settlement_dates), ore_file=assembly.entrypoint, source_files=files)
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
        flows.extend(fx_forward_cashflow_rows(trade,evaluation,context.base_currency))
    additional_results = ()
    if parse_npv_report_config(assembly.entrypoint).additional_results:
        # Reuse the same source-bound FX additional-results producer used by
        # the dedicated FX report route.  Convert its typed FX rows to the
        # native-result form so they can share one mixed report with swap
        # additional results.
        from ingot.adapters.report_inputs.exposure_fx_forward import (
            populate_exposure_fx_forward_additional_results,
        )
        from ingot.adapters.report_inputs.exposure_fx_manifest import _native_additional_results
        from xml.etree import ElementTree as ET

        files = assembly.source_files
        try:
            root = ET.parse(assembly.entrypoint).getroot()
        except (OSError, ET.ParseError) as exc:
            raise UnsupportedInputError("cannot read source FX report request") from exc
        fx_request = RunRequest(
            context, book.trades, paths.input_dir, paths.output_dir,
            files["marketDataFile"], files["fixingDataFile"], files["curveConfigFile"],
            files["conventionsFile"], files["marketConfigFile"],
            role.selector.requested_configuration, {},
            imply_todays_fixings=(root.findtext(
                "./Setup/Parameter[@name='implyTodaysFixings']", "N") == "Y"),
            fx_settlement_dates=dict(book.settlement_dates),
            ore_file=assembly.entrypoint, source_files=files,
        )
        population = populate_exposure_fx_forward_additional_results(
            fx_request, assembly=assembly)
        additional_results = _native_additional_results(
            population.rows, files["pricingEnginesFile"])
    assembly.assert_sources_unchanged()
    return ExposureOrdinaryRows(tuple(npv),tuple(flows),tuple(additional_results))
